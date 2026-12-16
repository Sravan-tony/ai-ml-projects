import cv2
import tensorflow as tf

model = tf.keras.models.load_model("emotion_cnn.keras")
labels = open("labels.txt").read().split()
cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for x, y, w, h in cc.detectMultiScale(gray, 1.3, 5):
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))[None, ..., None].astype("float32")
        p = model.predict(face, verbose=0)[0]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, f"{labels[p.argmax()]} {p.max():.2f}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.imshow("emotion", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
