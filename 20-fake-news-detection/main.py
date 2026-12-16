import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("news.csv")                      # columns: title, text, label (FAKE/REAL)
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
Xtr, Xte, ytr, yte = train_test_split(df["content"], df["label"], test_size=0.2,
                                      stratify=df["label"], random_state=7)
best, best_acc = None, 0
for name, clf in [("PassiveAggressive", PassiveAggressiveClassifier(max_iter=100)),
                  ("LogisticRegression", LogisticRegression(max_iter=1000))]:
    pipe = Pipeline([("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2),
                                                min_df=2)), ("clf", clf)])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    acc = accuracy_score(yte, pred)
    print(f"\n== {name}: accuracy {acc:.3f}")
    print(confusion_matrix(yte, pred))
    print(classification_report(yte, pred))
    if acc > best_acc:
        best, best_acc = pipe, acc
joblib.dump(best, "fake_news_model.joblib")

while True:
    text = input("\nPaste news text (empty to quit): ").strip()
    if not text:
        break
    print("→", best.predict([text])[0])
