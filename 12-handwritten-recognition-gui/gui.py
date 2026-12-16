import sys

import cv2
import numpy as np
import tensorflow as tf
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QImage, QPainter, QPen
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

model = tf.keras.models.load_model("char_cnn.keras")


class Canvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(280, 280)
        self.img = QImage(280, 280, QImage.Format_Grayscale8)
        self.img.fill(0)
        self.last = QPoint()

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        p = QPainter(self.img)
        p.setPen(QPen(Qt.white, 18, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawLine(self.last, e.pos())
        p.end()
        self.last = e.pos()
        self.update()

    def paintEvent(self, _):
        QPainter(self).drawImage(0, 0, self.img)

    def array(self):
        ptr = self.img.constBits()
        ptr.setsize(self.img.byteCount())
        return np.array(ptr).reshape(280, self.img.bytesPerLine())[:, :280]


def to_mnist(a):
    ys, xs = np.nonzero(a > 30)
    if not len(xs):
        return None
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 20 / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    y0, x0 = (28 - crop.shape[0]) // 2, (28 - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return out / 255.0


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Handwriting recognizer")
        self.canvas = Canvas()
        self.result = QLabel("Draw a digit")
        self.result.setStyleSheet("font-size: 28px")
        predict, clear = QPushButton("Predict"), QPushButton("Clear")
        predict.clicked.connect(self.predict)
        clear.clicked.connect(self.clear)
        buttons = QHBoxLayout()
        buttons.addWidget(predict)
        buttons.addWidget(clear)
        lay = QVBoxLayout(self)
        lay.addWidget(self.canvas)
        lay.addLayout(buttons)
        lay.addWidget(self.result)

    def predict(self):
        x = to_mnist(self.canvas.array())
        if x is None:
            return
        p = model.predict(x[None, ..., None], verbose=0)[0]
        self.result.setText(f"→ {p.argmax()}   ({p.max():.0%})")

    def clear(self):
        self.canvas.img.fill(0)
        self.canvas.update()
        self.result.setText("Draw a digit")


app = QApplication(sys.argv)
w = App()
w.show()
sys.exit(app.exec_())
