import sys
from pathlib import Path

import cv2

name = sys.argv[1] if len(sys.argv) > 1 else "person"
out = Path("dataset") / name
face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
cap = cv2.VideoCapture(0)
tracker, frame_no, capturing, saved = None, 0, False, 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    box = None
    if tracker is None or frame_no % 15 == 0:          # re-detect periodically
        faces = face_cc.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces):
            box = tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))
            tracker = cv2.TrackerCSRT_create()
            tracker.init(frame, box)
        else:
            tracker = None
    elif tracker is not None:
        ok, b = tracker.update(frame)
        box = tuple(int(v) for v in b) if ok else None
    frame_no += 1

    if box:
        x, y, w, h = box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        for ex, ey, ew, eh in eye_cc.detectMultiScale(gray[y:y + h, x:x + w], 1.1, 8):
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 0), 1)
        if capturing and saved < 100:
            out.mkdir(parents=True, exist_ok=True)
            crop = cv2.resize(gray[max(y, 0):y + h, max(x, 0):x + w], (200, 200))
            cv2.imwrite(str(out / f"{saved:03d}.jpg"), crop)
            saved += 1
    status = f"capturing {saved}/100" if capturing else "press c to capture"
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("faces", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("c"):
        capturing = True
    elif k == ord("q") or saved >= 100:
        break
