# Face Emotion Recognition (CNN on FER-2013)

**Level:** Intermediate

Trains a compact CNN on FER-2013 (48×48 grayscale, 7 emotions) with augmentation, then runs it on webcam faces.

## Dataset
FER-2013 image folders (Kaggle: `msambare/fer2013`) unzipped to `fer2013/train` and `fer2013/test`.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `realtime.py`

## Run
```bash
python train.py
python realtime.py
```
