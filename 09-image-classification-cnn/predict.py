import sys

import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("classifier.keras")
labels = open("labels.txt").read().split("\n")
size = model.input_shape[1:3]
for path in sys.argv[1:]:
    x = np.asarray(Image.open(path).convert("RGB").resize(size), dtype="float32")[None]
    p = model.predict(x, verbose=0)[0]
    print(f"{path}: {labels[p.argmax()]} ({p.max():.1%})")
