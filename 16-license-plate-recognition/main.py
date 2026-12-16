import re
import sys

import cv2
import easyocr
import numpy as np

reader = easyocr.Reader(["en"], gpu=False)
PLATE_RE = re.compile(r"[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}")


def order(pts):
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def find_plates(img):
    gray = cv2.bilateralFilter(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    cnts, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:15]:
        approx = cv2.approxPolyDP(c, 0.018 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        if 2 < w / max(h, 1) < 6 and w > 60:
            src = order(approx.reshape(4, 2).astype(np.float32))
            dst = np.array([[0, 0], [400, 0], [400, 100], [0, 100]], np.float32)
            yield approx, cv2.warpPerspective(gray, cv2.getPerspectiveTransform(src, dst), (400, 100))


def read(img):
    for approx, plate in find_plates(img):
        raw = "".join(reader.readtext(plate, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
        m = PLATE_RE.search(raw.replace(" ", "").upper())
        text = m.group() if m else raw
        if text:
            cv2.drawContours(img, [approx], -1, (0, 255, 0), 3)
            x, y = approx[0][0]
            cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            print("plate:", text)
            return text
    print("no plate found")
    return None


img = cv2.imread(sys.argv[1])
read(img)
cv2.imshow("plate", img)
cv2.waitKey(0)
