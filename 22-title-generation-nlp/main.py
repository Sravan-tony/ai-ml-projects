"""python main.py article.txt [--t5]   (or pipe text via stdin)"""
import re
import sys
from collections import Counter

import nltk

for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng"):
    nltk.download(pkg, quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP = set(stopwords.words("english"))
lem = WordNetLemmatizer()


def extractive_title(text, max_words=8):
    words = [lem.lemmatize(w.lower()) for w in nltk.word_tokenize(text) if w.isalpha()]
    freq = Counter(w for w in words if w not in STOP and len(w) > 2)
    tagged = nltk.pos_tag(nltk.word_tokenize(text))
    # candidate phrases: runs of adjectives/nouns
    phrases, cur = [], []
    for w, t in tagged:
        if t.startswith(("NN", "JJ")) and w.lower() not in STOP and w.isalpha():
            cur.append(w)
        elif cur:
            phrases.append(cur)
            cur = []
    if cur:
        phrases.append(cur)
    scored = sorted({" ".join(p): sum(freq[lem.lemmatize(w.lower())] for w in p) for p in phrases}.items(),
                    key=lambda kv: -kv[1])
    title, used = [], set()
    for phrase, _ in scored:
        ws = [w for w in phrase.split() if w.lower() not in used]
        if not ws or len(title) + len(ws) > max_words:
            continue
        title += ws
        used |= {w.lower() for w in ws}
    return " ".join(w.capitalize() for w in title)


def t5_title(text):
    from transformers import pipeline
    summarizer = pipeline("summarization", model="t5-small")
    out = summarizer("summarize: " + text, max_length=16, min_length=4, do_sample=False)[0]["summary_text"]
    return re.sub(r"\s+", " ", out).strip().rstrip(".").title()


args = [a for a in sys.argv[1:] if not a.startswith("--")]
text = open(args[0]).read() if args else sys.stdin.read()
print("Extractive:", extractive_title(text))
if "--t5" in sys.argv:
    print("T5        :", t5_title(text))
