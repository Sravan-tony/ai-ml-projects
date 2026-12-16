# Road Sign Recognition (GTSRB CNN)

**Level:** Advanced

CNN trained on the German Traffic Sign Recognition Benchmark (43 classes) with CLAHE-equalised images, then classifies signs in images or webcam frames.

## Dataset
GTSRB (Kaggle `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`) unzipped to `gtsrb/` (contains Train.csv, Test.csv, Train/, Test/).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `predict.py`
- `train_utils.py`
- `signs.py`

## Run
```bash
python train.py
python predict.py sign.png
```
