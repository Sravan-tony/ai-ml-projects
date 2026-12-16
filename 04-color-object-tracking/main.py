from collections import deque

import cv2
import numpy as np

cv2.namedWindow("tune")
for name, val, mx in [("H min", 29, 179), ("H max", 64, 179), ("S min", 86, 255),
                      ("S max", 255, 255), ("V min", 60, 255), ("V max", 255, 255)]:
    cv2.createTrackbar(name, "tune", val, mx, lambda _: None)

trail = deque(maxlen=40)
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    g = lambda n: cv2.getTrackbarPos(n, "tune")
    lo = np.array([g("H min"), g("S min"), g("V min")])
    hi = np.array([g("H max"), g("S max"), g("V max")])
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (11, 11), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.dilate(cv2.erode(cv2.inRange(hsv, lo, hi), None, iterations=2), None, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        (x, y), r = cv2.minEnclosingCircle(c)
        if r > 10:
            cv2.circle(frame, (int(x), int(y)), int(r), (0, 255, 255), 2)
            trail.appendleft((int(x), int(y)))
    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1], trail[i], (0, 0, 255), max(1, 8 - i // 5))
    cv2.imshow("track", frame)
    cv2.imshow("mask", mask)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
