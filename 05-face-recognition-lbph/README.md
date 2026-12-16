# Face Recognition with OpenCV (LBPH)

**Level:** Intermediate

Trains an LBPH face recogniser on `dataset/<name>/*.jpg` (create it with project 03) and recognises faces live with a confidence threshold.

## Dataset
Capture faces with `../03-face-detection-tracking/main.py <name>` and copy the `dataset/` folder here.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `recognize.py`

## Run
```bash
python train.py
python recognize.py
```
