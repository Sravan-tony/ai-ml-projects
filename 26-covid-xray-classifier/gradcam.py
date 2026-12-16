"""python gradcam.py image.png -> prints prediction, writes gradcam.png"""
import sys

import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("xray_densenet.keras")
labels = open("labels.txt").read().split("\n")
base = model.get_layer("densenet121")
head_layers = model.layers[model.layers.index(base) + 1:]

img = cv2.resize(cv2.imread(sys.argv[1]), (224, 224))
x = tf.keras.applications.densenet.preprocess_input(img[..., ::-1].astype("float32"))[None]
with tf.GradientTape() as tape:
    fmap = base(x, training=False)
    tape.watch(fmap)
    h = fmap
    for layer in head_layers:
        h = layer(h, training=False)
    cls = int(tf.argmax(h[0]))
    score = h[0, cls]
grads = tape.gradient(score, fmap)[0]
cam = tf.nn.relu(tf.reduce_sum(fmap[0] * tf.reduce_mean(grads, axis=(0, 1)), -1)).numpy()
cam = cv2.resize(cam / (cam.max() + 1e-8), (224, 224))
overlay = cv2.addWeighted(img, 0.6, cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), 0.4, 0)
cv2.imwrite("gradcam.png", overlay)
print(f"{labels[cls]} ({float(score):.1%}) -> gradcam.png")
