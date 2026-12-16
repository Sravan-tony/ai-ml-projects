# Image Classification with CNN (+ TFLite export)

**Level:** Intermediate

Generic image classifier: point it at `data/<class>/*.jpg`, it trains a CNN with augmentation, evaluates, saves Keras + TensorFlow Lite models (for Raspberry Pi deployment), and `predict.py` classifies new images.

## Dataset
Any folder of images: `data/cats/*.jpg`, `data/dogs/*.jpg`, …

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `predict.py`
- `predict_tflite.py`

## Run
```bash
python train.py data
python predict.py some.jpg
python predict_tflite.py some.jpg   # on the Pi
```
