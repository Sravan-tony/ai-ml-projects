# Sentiment Analysis of Tweets

**Level:** Intermediate

Cleans tweets (URLs, mentions, hashtags, emojis), scores them with VADER (lexicon, no training) and, if a labelled CSV is given, also trains and evaluates a TF-IDF + Logistic Regression model for comparison.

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
python main.py tweets.csv
```
