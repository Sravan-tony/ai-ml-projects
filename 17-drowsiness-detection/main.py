import time

import cv2
import mediapipe as mp
import numpy as np

LEFT = [362, 385, 387, 263, 373, 380]
RIGHT = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 81, 13, 311, 308, 402, 14, 178]
EAR_T, CLOSED_S, MAR_T = 0.21, 1.5, 0.6


def ear(p):
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]))


def mar(p):
    return (np.linalg.norm(p[1] - p[7]) + np.linalg.norm(p[2] - p[6]) + np.linalg.norm(p[3] - p[5])) / (
        2 * np.linalg.norm(p[0] - p[4]))


def beep():
    print("\a", end="", flush=True)            # replace with a buzzer GPIO on a Pi


mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
cap = cv2.VideoCapture(0)
closed_since, yawns, yawning = None, 0, False
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    status = "no face"
    if res.multi_face_landmarks:
        lm = np.array([(p.x * w, p.y * h) for p in res.multi_face_landmarks[0].landmark])
        e = (ear(lm[LEFT]) + ear(lm[RIGHT])) / 2
        m = mar(lm[MOUTH])
        if m > MAR_T and not yawning:
            yawns += 1
        yawning = m > MAR_T
        if e < EAR_T:
            closed_since = closed_since or time.time()
        else:
            closed_since = None
        drowsy = (closed_since and time.time() - closed_since > CLOSED_S) or yawns >= 3
        status = "DROWSY!" if drowsy else "awake"
        if drowsy:
            beep()
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12)
        cv2.putText(frame, f"EAR {e:.2f}  MAR {m:.2f}  yawns {yawns}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        for i in LEFT + RIGHT:
            cv2.circle(frame, tuple(lm[i].astype(int)), 2, (0, 255, 0), -1)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("drowsiness", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("r"):
        yawns = 0
    elif k == ord("q"):
        break
