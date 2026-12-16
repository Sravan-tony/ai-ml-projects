# Hand Gesture Recognition (CNN)

**Level:** Intermediate

Capture your own gesture dataset from a region of interest, train a small CNN on the thresholded hand silhouettes, then classify gestures live.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `common.py`
- `capture.py`
- `train.py`
- `predict.py`

## Run
```bash
python capture.py fist
python capture.py palm
python capture.py peace
python train.py
python predict.py
```
