import json
from pathlib import Path

import cv2

names = {int(k): v for k, v in json.loads(Path("names.json").read_text()).items()}
rec = cv2.face.LBPHFaceRecognizer_create()
rec.read("lbph_model.yml")
cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for x, y, w, h in cc.detectMultiScale(gray, 1.2, 5, minSize=(80, 80)):
        label, dist = rec.predict(cv2.resize(gray[y:y + h, x:x + w], (200, 200)))
        name = names[label] if dist < 70 else "Unknown"      # lower distance = better
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{name} ({dist:.0f})", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
