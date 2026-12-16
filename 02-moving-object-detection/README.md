# Moving Object Detection (OpenCV)

**Level:** Basic

Background subtraction (MOG2) + morphology + contours to box every moving object in a webcam or video file.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py            # webcam
python main.py video.mp4
```
