import cv2
import tensorflow as tf

from common import ROI, hand_mask

model = tf.keras.models.load_model("gesture_cnn.keras")
labels = open("labels.txt").read().split()
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    mask = hand_mask(frame)
    p = model.predict(mask[None, ..., None].astype("float32"), verbose=0)[0]
    cv2.rectangle(frame, ROI[:2], ROI[2:], (0, 255, 0), 2)
    cv2.putText(frame, f"{labels[p.argmax()]} {p.max():.2f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.imshow("gesture", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
