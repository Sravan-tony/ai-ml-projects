# Fake News Detection (TF-IDF + ML)

**Level:** Intermediate

TF-IDF features (uni+bi-grams) with Passive-Aggressive and Logistic Regression classifiers, confusion matrix, and an interactive prompt to test any headline or article.

## Dataset
`news.csv` with columns `title,text,label` (e.g. Kaggle *Fake and Real News* — merge Fake.csv/True.csv and add a label column).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py
```
