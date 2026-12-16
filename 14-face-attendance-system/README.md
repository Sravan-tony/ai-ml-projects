# Attendance System with Face Recognition (DL + SVM)

**Level:** Advanced

Register students (name + roll number) with webcam captures, extract 128-D deep face embeddings, train an SVM, and mark attendance once per day in a CSV with confidence threshold for unknown faces.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `register.py`
- `train.py`
- `attendance.py`

## Run
```bash
python register.py 101 "Asha"
python train.py
python attendance.py
```
