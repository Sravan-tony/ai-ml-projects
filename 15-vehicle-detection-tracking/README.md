# Vehicle Detection, Tracking & Counting (YOLOv8)

**Level:** Advanced

YOLOv8 with ByteTrack assigns persistent IDs to cars, buses, trucks and motorbikes, and counts each vehicle once when it crosses a virtual line.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py traffic.mp4
```
