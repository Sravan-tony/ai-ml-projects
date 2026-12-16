"""python main.py label.jpg   or   python main.py  (webcam, press space to OCR)"""
import re
import sys

import cv2
import pytesseract

PATTERNS = {
    "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "price": r"(?:₹|Rs\.?|MRP)\s*\d+(?:\.\d{2})?",
    "batch": r"\b(?:B\.?No|Batch|LOT)[\s.:]*[A-Z0-9-]+",
}


def ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    th = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    data = pytesseract.image_to_data(th, output_type=pytesseract.Output.DICT, config="--psm 6")
    for i, word in enumerate(data["text"]):
        if word.strip() and float(data["conf"][i]) > 60:
            x, y, w, h = (data[k][i] // 2 for k in ("left", "top", "width", "height"))
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 1)
    text = pytesseract.image_to_string(th, config="--psm 6")
    print("----- TEXT -----\n" + text.strip())
    for name, pat in PATTERNS.items():
        found = re.findall(pat, text, re.I)
        if found:
            print(f"{name}: {found}")
    return img


if len(sys.argv) > 1:
    cv2.imshow("ocr", ocr(cv2.imread(sys.argv[1])))
    cv2.waitKey(0)
else:
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("live (space = read, q = quit)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            cv2.imshow("ocr", ocr(frame.copy()))
        elif k == ord("q"):
            break
