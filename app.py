import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from rembg import remove, new_session
from io import BytesIO
from PIL import ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

# Character sets (ramps are adapted from the terminal_ascii_art project, MIT licensed).
# Each set starts with a space so the background stays blank.
CHARSETS = {
    "Detailed": " .`^\\,:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "Classic": " .:-=+*#%@",
    "Letters": " .,:;irsXA253hMHGS#9B&@",
}
CELL_W, CELL_H = 8, 14
MAX_PROCESS_WIDTH = 320    # AI background removal runs on frames this wide (speed)
FEATHER_CELLS = 3          # how many characters the subject fades over at its edge
SHARPEN_AMOUNT = 0.65      # edge recovery strength
SMOOTH_SCALE = 32.0        # changes this large or bigger pass through without blending
BG_AI = "AI (any background)"
BG_PLAIN = "Plain backdrop (fast)"
COLOR_ORIGINAL = "Original colors"
COLOR_GREEN = "Green terminal"
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",  # Linux (packages.txt)
    "/System/Library/Fonts/Menlo.ttc",                      # macOS
    "consolab.ttf", "consola.ttf",                          # Windows
]

# Palette: clean studio white with botanical green
BG = "#F7FAF8"
SURFACE = "#FFFFFF"
BORDER = "#CBD5D1"
TEXT = "#111827"
MUTED = "#4B5563"
GREEN = "#047857"
GREEN_HOVER = "#065F46"
SOFT_GREEN = "#ECFDF5"

THEME_CSS = f"""
<style>
.stApp {{
    background: {BG};
    color: {TEXT};
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ display: none; }}

/* Tight top, extra bottom room so the floating Manage app button never covers the buttons */
.block-container {{
    max-width: 960px;
    padding-top: 0.25rem;
    padding-bottom: 8rem;
}}

/* Header */
.app-header {{ text-align: center; margin: 0 0 0.5rem 0; }}
.app-title {{
    font-size: 1.4rem;
    font-weight: 800;
    color: {TEXT};
    margin: 0;
    letter-spacing: -0.01em;
}}
.app-sub {{
    color: {MUTED};
    font-size: 0.9rem;
    margin: 0.15rem 0 0.4rem 0;
}}
.badges {{
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    background: {SOFT_GREEN};
    color: {GREEN};
    border: 1px solid {BORDER};
    font-size: 0.8rem;
    font-weight: 600;
}}

/* Tighter gaps between widgets */
[data-testid="stVerticalBlock"] {{ gap: 0.6rem; }}

/* Keep two-column rows side by side, even on phones */
[data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    gap: 0.6rem;
}}
[data-testid="column"], [data-testid="stColumn"] {{
    width: auto !important;
    min-width: 0 !important;
    flex: 1 1 0 !important;
}}

/* Text */
[data-testid="stMarkdownContainer"] p {{ color: {TEXT}; }}
[data-testid="stWidgetLabel"] p {{ color: {TEXT} !important; font-weight: 600; }}

/* Radio options: short labels, slightly smaller, never wrapped */
[data-testid="stRadio"] label {{ white-space: nowrap; }}
[data-testid="stRadio"] label p, [data-testid="stRadio"] label div {{
    color: {TEXT} !important;
    font-size: 0.88rem !important;
}}

/* Control panels: white cards with sage borders */
[data-testid="column"] > div, [data-testid="stColumn"] > div {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 0.6rem 0.9rem;
}}

/* Advanced settings expander */
[data-testid="stExpander"] {{
    background: {SURFACE};
    border: 1px solid {BORDER} !important;
    border-radius: 12px;
}}

/* File uploader: compact card */
[data-testid="stFileUploader"] section {{
    background: {SURFACE} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 12px;
    padding: 0.6rem 0.9rem !important;
}}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploaderDropzoneInstructions"] * {{ color: {MUTED} !important; }}
[data-testid="stFileUploader"] button {{
    background: {SURFACE} !important;
    color: {GREEN} !important;
    border: 1px solid {GREEN} !important;
    border-radius: 999px;
}}

/* Buttons: white text on dark green, including the text inside the button */
.stButton > button, .stDownloadButton > button {{
    background: {GREEN};
    color: #FFFFFF !important;
    border: 1px solid {GREEN};
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.4rem;
}}
.stButton > button p, .stButton > button span,
.stDownloadButton > button p, .stDownloadButton > button span {{
    color: #FFFFFF !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: {GREEN_HOVER};
    border-color: {GREEN_HOVER};
    color: #FFFFFF !important;
}}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{
    outline: 3px solid rgba(4, 120, 87, 0.35);
    outline-offset: 2px;
}}

/* Progress bar and output */
[data-testid="stProgress"] > div > div > div > div {{ background: {GREEN} !important; }}
video, img {{ border-radius: 12px; border: 1px solid {BORDER}; }}

/* Phones */
@media (max-width: 640px) {{
    .block-container {{ padding-left: 0.6rem; padding-right: 0.6rem; }}
    .app-title {{ font-size: 1.2rem; }}
    [data-testid="stRadio"] label p, [data-testid="stRadio"] label div {{
        font-size: 0.85rem !important;
    }}
}}
</style>
"""


@st.cache_resource(show_spinner="Loading background model (first time only)...")
def get_session():
    return new_session("u2netp")


@st.cache_resource
def get_glyph_masks(chars):
    font = None
    for path in FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(path, 14)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    masks = np.zeros((len(chars), CELL_H, CELL_W), dtype=np.float32)
    for i, ch in enumerate(chars):
        cell = Image.new("L", (CELL_W, CELL_H), 0)
        ImageDraw.Draw(cell).text((0, 0), ch, fill=255, font=font)
        masks[i] = np.asarray(cell, dtype=np.float32) / 255.0
    return masks


def extract_subject(rgb_full, cols, rows, bg_mode, session):
    """Return the frame at character-grid size (rgb, 0-255) and a boolean subject mask."""
    if bg_mode == BG_AI:
        h, w = rgb_full.shape[:2]
        scale = min(1.0, MAX_PROCESS_WIDTH / w)
        small_in = cv2.resize(rgb_full, (max(1, int(w * scale)), max(1, int(h * scale))),
                              interpolation=cv2.INTER_AREA)
        cut = np.asarray(remove(Image.fromarray(small_in), session=session).convert("RGBA"))
        alpha = cv2.resize(cut[..., 3], (cols, rows), interpolation=cv2.INTER_LANCZOS4)
        alpha = alpha.astype(np.float32) / 255.0
        rgb = cv2.resize(cut[..., :3], (cols, rows), interpolation=cv2.INTER_LANCZOS4)
        rgb = rgb.astype(np.float32) * alpha[..., None]
        return rgb, alpha > 0.5

    # Plain backdrop: near-white, low-saturation pixels connected to the frame's border
    rgb = cv2.resize(rgb_full, (cols, rows), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    lum = rgb.mean(axis=2) / 255.0
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    backdrop = ((lum > 0.8) & (sat < 30)).astype(np.uint8)
    _, labels = cv2.connectedComponents(backdrop, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    background = np.isin(labels, border) & (backdrop > 0)
    return rgb, ~background


def smooth_rgb(current, previous, factor):
    """Adaptive temporal smoothing.
    Small frame-to-frame changes blend toward the previous frame, which reduces shimmer.
    Large changes pass through, so moving edges stay sharp.
    factor: 1 = off, 0 = strongest smoothing."""
    if previous is None or factor >= 0.999:
        return current
    diff = np.abs(current - previous).max(axis=2, keepdims=True)
    blend = factor + (1.0 - factor) * np.clip(diff / SMOOTH_SCALE, 0.0, 1.0)
    return previous + (current - previous) * blend


def sharpen_rgb(rgb):
    """Edge recovery after shrinking (unsharp mask)."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), 0.6)
    diff = rgb - blurred
    mask = (np.abs(diff) > 3).astype(np.float32)   # ignore tiny noise
    return np.clip(rgb + diff * SHARPEN_AMOUNT * mask, 0, 255)


def compute_ink(rgb, fg):
    """Character density per cell: local contrast boost, tone stretch, feathered edges."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
    local = cv2.GaussianBlur(gray, (5, 5), 0)
    lum = np.clip(gray + (gray - local) * 1.6, 0, 1)

    if fg.any():   # stretch the subject's tones across the full character range
        lo, hi = np.percentile(lum[fg], [3, 97])
        lum = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)

    dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 3)
    fade = np.clip(dist / FEATHER_CELLS, 0, 1)

    n = np.clip((lum - 0.04) / 0.92, 0, 1)
    ink = (0.2 + 0.8 * np.power(n, 0.85)) * (0.45 + 0.55 * fade)
    ink = ink * (fade > 0)          # background stays empty
    return ink.astype(np.float32)


def make_colors(rgb, ink, mode):
    if mode == COLOR_GREEN:
        col = np.zeros(ink.shape + (3,), dtype=np.float32)
        col[..., 1] = np.clip(ink * 255 * 1.25, 0, 255)
        return col
    grey = rgb.mean(axis=2, keepdims=True)
    sat = grey + (rgb - grey) * 1.35
    m = np.maximum(sat.max(axis=2, keepdims=True), 1.0)
    value = (120 + ink * 135)[..., None]
    return np.clip(sat / m * value, 0, 255)


def render(idx, colors, masks, rows, cols):
    glyphs = masks[idx]
    glyphs = glyphs.transpose(0, 2, 1, 3).reshape(rows * CELL_H, cols * CELL_W)
    color_big = np.repeat(np.repeat(colors, CELL_H, axis=0), CELL_W, axis=1)
    return np.clip(glyphs[..., None] * color_big, 0, 255)


def add_glow(canvas):
    """Soft neon bloom: a blurred, low-resolution copy added back on top."""
    h, w = canvas.shape[:2]
    small = cv2.resize(canvas, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 2.5)
    blur = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(canvas + blur * 0.7, 0, 255)


def process_frame(frame_bgr, cols, rows, masks, session, bg_mode, color_mode, glow,
                  quant, smoothing, invert, prev_rgb):
    rgb_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb, fg = extract_subject(rgb_full, cols, rows, bg_mode, session)

    # Smooth first, keep the smoothed copy for the next frame, then sharpen for display.
    smoothed = smooth_rgb(rgb, prev_rgb, smoothing)
    sharp = sharpen_rgb(smoothed)
    ink = compute_ink(sharp, fg)

    n_chars = masks.shape[0]
    idx = np.clip(np.round(ink * (n_chars - 1)).astype(int), 0, n_chars - 1)
    if invert:
        # Reverse the ramp for subject cells only; the background stays blank.
        idx = np.where(ink > 0, (n_chars - 1) - idx, 0)

    colors = make_colors(sharp, ink, color_mode)
    if color_mode != COLOR_GREEN and quant > 1:
        colors = np.round(colors / quant) * quant   # fewer, cleaner colour steps
    canvas = render(idx, colors, masks, rows, cols)
    if glow:
        canvas = add_glow(canvas)
    return canvas.astype(np.uint8), smoothed


def mux_audio(silent_path, source_path, output_path):
    if not shutil.which("ffmpeg"):
        os.replace(silent_path, output_path)
        return False
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", silent_path, "-i", source_path,
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        output_path,
    ]
    if subprocess.run(cmd).returncode == 0:
        os.remove(silent_path)
        return True
    os.replace(silent_path, output_path)
    return False


def convert(input_path, output_path, chars, cols, color_mode, bg_mode, glow, quant,
            smoothing, invert, max_seconds, progress, status):
    masks = get_glyph_masks(chars)
    session = get_session() if bg_mode == BG_AI else None

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * max_seconds)

    rows = max(1, round(cols * (src_h / src_w) * CELL_W / CELL_H))
    out_size = (cols * CELL_W, rows * CELL_H)
    silent_tmp = output_path + ".silent.mp4"
    writer = cv2.VideoWriter(silent_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

    n = 0
    prev_rgb = None
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        canvas, prev_rgb = process_frame(frame, cols, rows, masks, session, bg_mode,
                                         color_mode, glow, quant, smoothing, invert, prev_rgb)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        n += 1
        progress.progress(min(n / max_frames, 1.0))
        status.write(f"Rendering frame {n} / {max_frames}")

    cap.release()
    writer.release()
    status.write("Adding audio...")
    has_audio = mux_audio(silent_tmp, input_path, output_path)
    return n, has_audio


def convert_image(data, chars, cols, color_mode, bg_mode, glow, quant, invert):
    """Convert one image (JPG, PNG, WEBP, BMP, HEIC) to an ASCII PNG."""
    try:
        img = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    except Exception:
        if not HEIC_OK:
            raise ValueError("HEIC is not supported on this server. Add pillow-heif to requirements.txt.")
        raise ValueError("Could not read this image. Try a JPG or PNG file.")
    frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    masks = get_glyph_masks(chars)
    session = get_session() if bg_mode == BG_AI else None
    src_h, src_w = frame.shape[:2]
    rows = max(1, round(cols * (src_h / src_w) * CELL_W / CELL_H))
    canvas, _ = process_frame(frame, cols, rows, masks, session, bg_mode, color_mode,
                              glow, quant, 1.0, invert, None)
    ok, png = cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Could not encode the result.")
    return png.tobytes()


st.set_page_config(page_title="ASCII Converter", page_icon="🎵", layout="centered")
st.markdown(THEME_CSS, unsafe_allow_html=True)

# Header slot: filled after the Input type is chosen so the badge can change.
header_slot = st.empty()

media = st.radio("Input type", ["Video", "Image"], horizontal=True)

badge_text = "PNG · ASCII" if media == "Image" else "MP4 · ASCII · Audio kept"
header_slot.markdown(
    '<div class="app-header">'
    '<h1 class="app-title">ASCII Converter</h1>'
    '<p class="app-sub">Turn a video or image into ASCII art.</p>'
    f'<span class="badges">{badge_text}</span>'
    '</div>',
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Upload your file",
        type=["mp4", "mov", "avi", "mkv", "webm"] if media == "Video" else ["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif"],
)

COLOR_LABELS = {COLOR_ORIGINAL: "Original", COLOR_GREEN: "Green"}
BG_LABELS = {BG_PLAIN: "Plain (fast)", BG_AI: "AI (any)"}

c1, c2 = st.columns(2)
with c1:
    mode = st.radio(
        "Color mode",
        [COLOR_ORIGINAL, COLOR_GREEN],
        format_func=lambda v: COLOR_LABELS[v],
    )
with c2:
    bg_mode = st.radio(
        "Background",
        [BG_PLAIN, BG_AI],
        format_func=lambda v: BG_LABELS[v],
        help="Plain backdrop: fast, works for white or plain walls. AI: works for any background, but slower.",
    )

CHARSET_HELP = "Detailed has the most shades. Letters looks like text."

if media == "Video":
    c3, c4 = st.columns(2)
    with c3:
        charset_name = st.selectbox("Character set", list(CHARSETS.keys()), index=0,
                                    help=CHARSET_HELP)
    with c4:
        max_seconds = st.slider("Max length (seconds)", 1, 10, 5,
                                help="Longer clips take much longer.")
else:
    charset_name = st.selectbox("Character set", list(CHARSETS.keys()), index=0,
                                help=CHARSET_HELP)
    max_seconds = 5   # not used for images

with st.expander("Advanced settings", expanded=False):
    a1, a2 = st.columns(2)
    with a1:
        cols = st.slider("Characters per row", 60, 310, 170,
                         help="More characters = more detail, but slower. 150 to 200 is a good range.")
        smoothing = st.slider("Smoothing", 0.0, 1.0, 0.65, 0.05,
                              help="Lower = smoother, less shimmer. 1 = off. Video only.")
    with a2:
        quant = st.slider("Color steps", 1, 16, 4,
                          help="Higher = fewer, cleaner colours. Only used in Original colors mode.")
        invert = st.checkbox("Invert brightness", value=False,
                             help="Dark areas become dense characters and bright areas become light ones.")
        glow = st.checkbox("Neon glow", value=True)

if uploaded and st.button("Convert", type="primary"):
    if media == "Image":
        try:
            png = convert_image(uploaded.getvalue(), CHARSETS[charset_name], cols, mode,
                                bg_mode, glow, quant, invert)
        except Exception as e:
            st.error(f"Conversion failed: {e}")
            st.stop()
        st.image(png)
        st.download_button("Download PNG", png, file_name="ascii_image.png", mime="image/png")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "input" + os.path.splitext(uploaded.name)[1])
            out_path = os.path.join(tmp, "ascii_output.mp4")
            with open(in_path, "wb") as f:
                f.write(uploaded.getbuffer())

            progress = st.progress(0.0)
            status = st.empty()
            try:
                n, has_audio = convert(
                    in_path, out_path, CHARSETS[charset_name], cols, mode, bg_mode, glow, quant,
                    smoothing, invert, max_seconds, progress, status,
                )
            except Exception as e:
                st.error(f"Conversion failed: {e}")
                st.stop()

            status.write(f"Done: {n} frames." + ("" if has_audio else " (No audio. Install ffmpeg to keep sound.)"))
            with open(out_path, "rb") as f:
                video_bytes = f.read()
            st.video(video_bytes)
            st.download_button("Download MP4", video_bytes, file_name="ascii_video.mp4", mime="video/mp4")
