# Leaf Disease Detection (Transfer Learning)

**Level:** Advanced

Fine-tunes MobileNetV2 (ImageNet weights) on PlantVillage leaf images: frozen-base training then partial unfreezing. Predicts disease class and confidence for a leaf photo.

## Dataset
PlantVillage dataset (Kaggle `emmarex/plantdisease`) in `plantvillage/<class>/*.jpg`.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `predict.py`

## Run
```bash
python train.py
python predict.py leaf.jpg
```
