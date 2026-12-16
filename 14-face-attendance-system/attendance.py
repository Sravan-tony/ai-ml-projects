import pickle
from datetime import datetime
from pathlib import Path

import cv2
import face_recognition
import pandas as pd

clf = pickle.load(open("svm.pkl", "rb"))
names = pd.read_csv("students.csv", dtype=str).drop_duplicates("roll").set_index("roll")["name"]
today = datetime.now().strftime("%Y-%m-%d")
sheet = Path(f"attendance_{today}.csv")
marked = set(pd.read_csv(sheet, dtype=str)["roll"]) if sheet.exists() else set()
if not sheet.exists():
    sheet.write_text("roll,name,time\n")

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)[:, :, ::-1]
    locs = face_recognition.face_locations(small)
    for (t, r, b, l), enc in zip(locs, face_recognition.face_encodings(small, locs)):
        probs = clf.predict_proba([enc])[0]
        roll = clf.classes_[probs.argmax()]
        ok_ = probs.max() > 0.6
        label = f"{names.get(roll, roll)} {probs.max():.0%}" if ok_ else "Unknown"
        if ok_ and roll not in marked:
            marked.add(roll)
            with open(sheet, "a") as f:
                f.write(f"{roll},{names.get(roll, '')},{datetime.now():%H:%M:%S}\n")
            print("marked", roll)
        color = (0, 200, 0) if ok_ else (0, 0, 255)
        cv2.rectangle(frame, (l * 2, t * 2), (r * 2, b * 2), color, 2)
        cv2.putText(frame, label, (l * 2, b * 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"present: {len(marked)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.imshow("attendance", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
