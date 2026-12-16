import sys

import cv2

src = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(src)
sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while True:
    ok, frame = cap.read()
    if not ok:
        break
    mask = sub.apply(frame)
    mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]        # drop shadows (127)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    moving = 0
    for c in cnts:
        if cv2.contourArea(c) < 800:
            continue
        moving += 1
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(frame, f"moving objects: {moving}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("motion", frame)
    cv2.imshow("mask", mask)
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break
