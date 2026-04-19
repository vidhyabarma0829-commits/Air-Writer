# Air Writing and Character Recognition

This is an OpenCV Python project where a user can draw alphabets or numbers in the camera frame with an index finger. The trained models then recognize the written alphabet or digit.

## macOS Requirements

- macOS with camera access enabled for Terminal or your IDE.
- Python 3.11 or 3.12.
- `pip` and `venv`, which are included with the official Python installer.

If macOS blocks the camera, open **System Settings > Privacy & Security > Camera** and allow Terminal, VS Code, PyCharm, or the app you use to run Python.

## Setup From Terminal

```bash
cd /path/to/Air-Writing-and-Character-Recognition-main
chmod +x setup_macos.sh run.sh
./setup_macos.sh
```

## Run the Web App

```bash
./run.sh
```

Open:

```text
http://127.0.0.1:5000/
```

Click the feature/start link on the site to open the OpenCV camera window.
On macOS, the camera window is launched as a separate Python process because OpenCV/Pygame GUI windows must run on the main thread.

## Run the Painter Directly

```bash
source .venv/bin/activate
python VirtualPainter.py
```

## Controls

- `A`: alphabet recognition mode
- `N`: number recognition mode
- `O`: recognition off / clear current prediction state
- `Q` or `Esc`: quit the camera window

## Notes

- The older `keyboard` dependency was removed because it often needs elevated permissions on macOS. Keyboard controls are now handled through the OpenCV window.
- The legacy `requirement.txt` file is kept for compatibility and points to `requirements.txt`.
