# COVID-19 Chest X-Ray Classifier (Transfer Learning)

**Level:** Advanced

Fine-tunes DenseNet121 on chest X-rays (COVID / Normal / Viral Pneumonia), reports per-class metrics, and produces a Grad-CAM heat map to show which lung regions drove the prediction. **Educational only — not a medical device.**

## Dataset
COVID-19 Radiography Database (Kaggle `tawsifurrahman/covid19-radiography-database`) arranged as `xray/<class>/*.png`.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `gradcam.py`

## Run
```bash
python train.py
python gradcam.py sample.png
```
