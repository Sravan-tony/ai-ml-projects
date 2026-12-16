import cv2

ROI = (350, 80, 600, 330)   # x1, y1, x2, y2 in a 640x480 frame
SIZE = 64


def hand_mask(frame):
    x1, y1, x2, y2 = ROI
    roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(roi, (0, 30, 60), (25, 255, 255))         # skin range; tune for lighting
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, None, iterations=3)
    return cv2.resize(cv2.GaussianBlur(mask, (5, 5), 0), (SIZE, SIZE))
