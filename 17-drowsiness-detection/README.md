# Real-time Driver Drowsiness Detection

**Level:** Advanced

Uses MediaPipe Face Mesh landmarks to compute the Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (yawn). Sounds an alarm when eyes stay closed for ~1.5 s or repeated yawns are seen. No dlib model download needed.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py   # r = reset yawn count
```
