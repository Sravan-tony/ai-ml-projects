# Speech Recognition with CNN (Keyword Spotting)

**Level:** Advanced

Trains a CNN on log-mel spectrograms of the Google Speech Commands mini dataset (8 words: yes, no, up, down, left, right, go, stop), then listens to the microphone and recognises words in real time.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `train.py`
- `features.py`
- `listen.py`

## Run
```bash
python train.py
python listen.py
```
