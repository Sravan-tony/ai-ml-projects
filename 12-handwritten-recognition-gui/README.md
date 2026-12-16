# Handwritten Character Recognition with GUI (PyQt5)

**Level:** Intermediate

CNN trained on MNIST digits (auto-downloaded; swap in EMNIST or any script's character set), with a PyQt5 drawing canvas that preprocesses your strokes the same way MNIST was built (crop, 20×20 fit, centre in 28×28).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `gui.py`

## Run
```bash
python train.py
python gui.py
```
