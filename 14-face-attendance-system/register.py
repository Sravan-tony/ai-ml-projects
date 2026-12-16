"""python register.py <roll_no> "<name>"  — captures 20 face images."""
import csv
import sys
from pathlib import Path

import cv2
import face_recognition

roll, name = sys.argv[1], sys.argv[2]
out = Path("faces") / roll
out.mkdir(parents=True, exist_ok=True)
students = Path("students.csv")
if not students.exists():
    students.write_text("roll,name\n")
with open(students, "a", newline="") as f:
    csv.writer(f).writerow([roll, name])

cap = cv2.VideoCapture(0)
n = 0
while n < 20:
    ok, frame = cap.read()
    if not ok:
        break
    locs = face_recognition.face_locations(frame[:, :, ::-1])
    if len(locs) == 1:
        cv2.imwrite(str(out / f"{n:02d}.jpg"), frame)
        n += 1
        cv2.waitKey(150)
    cv2.putText(frame, f"{name}: {n}/20", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("register", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
