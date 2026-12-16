# Label Reading with OCR (Tesseract)

**Level:** Basic

Reads text from product labels in images or live webcam: preprocessing, Tesseract OCR with word-level confidence boxes, and optional regex extraction of dates/prices/batch numbers.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
sudo apt install tesseract-ocr
python main.py label.jpg
```
