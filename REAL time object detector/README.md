# Real-Time Object Detector

This app uses your webcam and a pretrained YOLO-World model to draw bounding
boxes and names for objects from a list of text prompts. The default prompts
include common items such as a pen, pencil, marker, highlighter, and rubber
eraser. The model window opens fullscreen while preserving the camera image's
proportions, adding black bars if needed instead of stretching it. Press **Q**
or **Esc** to close the window.

Open-vocabulary detection can recognize more kinds of objects than a fixed
label model, but it is not guaranteed to identify every unfamiliar object.
It can only look for the names in its prompt list, and its predictions may be
incorrect.

## Setup

In PowerShell, from this folder:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you do not have a virtual environment yet, create one first with
`python -m venv .venv`.

## Run

```powershell
python detector.py
```

On its first run, Ultralytics downloads the default `yolov8s-world.pt` model,
so an internet connection is needed. To choose a different webcam or
confidence threshold, for example:

```powershell
python detector.py --camera 1 --confidence 0.5
```

The default confidence threshold is `0.45`. A higher threshold can hide
uncertain detections, but may also miss real objects. Toothbrush is not in the
default prompt list; add it explicitly if you want to detect one.

You can provide your own list of object names. Put multiword names in quotes:

```powershell
python detector.py --classes "rubber eraser" pen pencil marker highlighter toothbrush
```

The model compares objects to the names you provide, so include the kinds of
things you expect to show it. Use `python detector.py --help` to see all options.

