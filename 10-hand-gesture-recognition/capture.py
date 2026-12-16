"""python capture.py <gesture_name>  — hold the gesture in the green box, press c to record 300 images."""
import sys
from pathlib import Path

import cv2

from common import ROI, hand_mask

out = Path("gestures") / sys.argv[1]
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(0)
n, rec = len(list(out.glob("*.png"))), False
while n < 300:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    mask = hand_mask(frame)
    if rec:
        cv2.imwrite(str(out / f"{n:04d}.png"), mask)
        n += 1
    cv2.rectangle(frame, ROI[:2], ROI[2:], (0, 255, 0), 2)
    cv2.putText(frame, f"{sys.argv[1]}: {n}/300 {'REC' if rec else '(c to record)'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("capture", frame)
    cv2.imshow("mask", mask)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("c"):
        rec = True
    elif k == ord("q"):
        break
