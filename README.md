# Air Drawing App

A real-time computer vision project that lets users draw in the air using hand
gestures. The app uses OpenCV for webcam processing and MediaPipe for hand
landmark detection. The index fingertip acts as the drawing pointer, while a
simple gesture-based interface controls drawing, color selection, clearing, and
saving.

## Features

- Real-time hand tracking from a webcam
- MediaPipe hand landmarks displayed on the camera feed
- Gesture-based drawing using the index fingertip
- OpenCV webcam processing and frame rendering
- Interactive top toolbar for color selection and clearing the canvas
- Drawing save feature that exports PNG files to the `drawings/` folder
- FPS display for basic performance feedback
- Clean Python implementation with simple, readable functions

## Installation

1. Create a virtual environment:

```powershell
python -m venv .venv
```

2. Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

The MediaPipe hand landmarker model is included at
`models/hand_landmarker.task`.

## How To Run

```powershell
python main.py
```

Make sure your webcam is connected and camera permissions are enabled.

## Controls

- `q`: quit the app
- `c`: clear the canvas
- `s`: save the current drawing as a PNG file

## Gestures

- Index finger up: draw
- Index and middle fingers up: move/select mode
- Touch a toolbar button with the index fingertip while index and middle
  fingers are up: select a color or clear the canvas

## Screenshots

Add screenshots or demo frames to the `screenshots/` folder. Good examples to
include:

- Hand landmarks on the webcam feed
- Gesture-based drawing in progress
- Interactive toolbar color selection
- Saved drawing output

## Technologies Used

- Python
- OpenCV
- MediaPipe Tasks
- NumPy
