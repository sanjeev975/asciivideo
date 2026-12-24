# ASCII Video Converter

Turn a short video into ASCII art. Each frame's background is removed, the subject is drawn with characters chosen by brightness, and the original audio is added back to the result.

## Features

- Supports MP4, MOV, AVI, MKV, and WebM input
- Adjustable detail: 60 to 310 characters per row
- Three character sets: Detailed, Classic, and Letters
- Invert brightness, neon glow, and smoothing to reduce flicker
- Original colours with adjustable colour steps, or green terminal mode
- Two background modes: AI removal for any background, or a fast plain-backdrop mode
- Keeps the original audio and exports an MP4

## Requirements

- Python 3.10 or newer
- FFmpeg on your PATH, for audio (optional: without it the video still converts, just silently)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address Streamlit shows in your browser.

## Tips

- Start with short clips (5 seconds is the default). Longer clips and higher character counts take much longer.
- Use the plain backdrop mode for white or plain backgrounds, since it is much faster.
- MP4 (H.264) is the most reliable input format.

## Credits

This project builds on ideas and code from these MIT-licensed projects:

- **[terminal_ascii_art](https://github.com/TFQ0/ASCII-Art)** by TFQ0. The character sets, brightness mapping, Lanczos resizing, edge sharpening, and adaptive temporal smoothing are adapted from this project.
- **[animated-ASCII-portrait](https://github.com/aiwithaarzoo/animated-ASCII-portrait)** by aiwithaarzoo. The local contrast boost, tone stretching, feathered edges, and plain-backdrop background removal are inspired by this project.
- **[ASCII Art & Terminal Renderer](https://github.com/RipperdocNiladri/ASCII-Art)** by RipperdocNiladri. Its documented options for character detail, color quantization, and smoothing informed the controls in this app.

Background removal uses [rembg](https://github.com/danielgatis/rembg), and the web interface uses [Streamlit](https://streamlit.io).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.