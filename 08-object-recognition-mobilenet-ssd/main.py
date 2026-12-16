import time

import cv2
import numpy as np

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
           "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
           "train", "tvmonitor"]
COLORS = np.random.default_rng(1).integers(0, 255, (len(CLASSES), 3)).tolist()
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")
cap = cv2.VideoCapture(0)
t0, frames = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5))
    for d in net.forward()[0, 0]:
        if d[2] < 0.5:
            continue
        i = int(d[1])
        x1, y1, x2, y2 = (d[3:7] * [w, h, w, h]).astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[i], 2)
        cv2.putText(frame, f"{CLASSES[i]} {d[2]:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[i], 2)
    frames += 1
    cv2.putText(frame, f"FPS {frames / (time.time() - t0):.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("objects", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
