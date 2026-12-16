import cv2
import numpy as np

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def prep_frame(bgr, size=32):
    img = cv2.resize(bgr, (size, size))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return (cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) / 255.0).astype(np.float32)
