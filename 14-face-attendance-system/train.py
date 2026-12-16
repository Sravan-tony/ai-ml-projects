import pickle
from pathlib import Path

import face_recognition
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

X, y = [], []
for img in Path("faces").glob("*/*.jpg"):
    enc = face_recognition.face_encodings(face_recognition.load_image_file(img))
    if enc:
        X.append(enc[0])
        y.append(img.parent.name)
clf = SVC(kernel="linear", probability=True)
if len(set(y)) > 1:
    print("CV accuracy:", cross_val_score(clf, X, y, cv=min(5, len(X) // len(set(y)))).mean())
clf.fit(X, y)
pickle.dump(clf, open("svm.pkl", "wb"))
print(f"trained on {len(X)} images / {len(set(y))} students")
