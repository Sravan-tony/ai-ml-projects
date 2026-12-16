"""python main.py                    -> interactive VADER
   python main.py tweets.csv         -> CSV with columns text,label (positive/negative/neutral)"""
import re
import sys

import nltk
import pandas as pd

nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()


def clean(t):
    t = re.sub(r"https?://\S+|www\.\S+", "", str(t))
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def vader_label(t):
    c = vader.polarity_scores(t)["compound"]
    return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"


if len(sys.argv) > 1:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    df = pd.read_csv(sys.argv[1])
    df["clean"] = df["text"].map(clean)
    print("== VADER (no training)")
    print(classification_report(df["label"], df["clean"].map(vader_label), zero_division=0))
    Xtr, Xte, ytr, yte = train_test_split(df["clean"], df["label"], test_size=0.2, random_state=0)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000))
    clf.fit(Xtr, ytr)
    print("== TF-IDF + Logistic Regression")
    print(classification_report(yte, clf.predict(Xte), zero_division=0))
else:
    while True:
        t = input("tweet> ").strip()
        if not t:
            break
        s = vader.polarity_scores(clean(t))
        print(vader_label(clean(t)), s)
