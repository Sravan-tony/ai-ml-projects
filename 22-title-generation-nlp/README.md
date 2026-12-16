# Title Generation from a Paragraph (NLP)

**Level:** Intermediate

Two approaches: (1) extractive — NLTK tokenisation, stop-word removal, lemmatisation and TF-weighted keyphrase scoring build a short title; (2) abstractive — a pre-trained T5 summarisation model (`--t5`).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py sample.txt
python main.py sample.txt --t5
```
