import sys
from collections import defaultdict

import cv2
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}   # COCO ids
model = YOLO("yolov8n.pt")                                     # auto-downloads
src = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(src)
line_y = None
last_y, counted = {}, set()
counts = defaultdict(int)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    line_y = line_y or int(frame.shape[0] * 0.6)
    res = model.track(frame, persist=True, classes=list(VEHICLES), verbose=False, tracker="bytetrack.yaml")[0]
    if res.boxes.id is not None:
        for box, tid, cls in zip(res.boxes.xyxy.int().tolist(), res.boxes.id.int().tolist(),
                                 res.boxes.cls.int().tolist()):
            x1, y1, x2, y2 = box
            cy = (y1 + y2) // 2
            if tid in last_y and tid not in counted and (last_y[tid] - line_y) * (cy - line_y) < 0:
                counted.add(tid)
                counts[VEHICLES[cls]] += 1
            last_y[tid] = cy
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{VEHICLES[cls]} #{tid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 2)
    summary = "  ".join(f"{k}:{v}" for k, v in counts.items()) or "no vehicles yet"
    cv2.putText(frame, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("traffic", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
print(dict(counts))
