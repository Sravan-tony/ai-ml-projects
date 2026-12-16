# Face Detection, Tracking & Dataset Capture

**Level:** Basic

Haar-cascade face + eye detection with a CSRT tracker between detections for smooth tracking. Press `c` to start saving face crops to `dataset/<name>/` (used by the recognition project).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py <your_name>
```
