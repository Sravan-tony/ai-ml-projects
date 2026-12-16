# License Plate Recognition (ANPR)

**Level:** Advanced

Finds plate-shaped rectangles with edge detection + contour approximation, perspective-corrects them, and reads characters with EasyOCR. Results are cleaned with a regex for Indian plate format (e.g. TN09AB1234). OpenALPR Cloud (used in the course) has been retired, so this runs fully offline.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py car.jpg
```
