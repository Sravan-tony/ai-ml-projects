import sys

import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("leaf_disease.keras")
labels = open("labels.txt").read().split("\n")
for path in sys.argv[1:]:
    x = np.asarray(Image.open(path).convert("RGB").resize((224, 224)), dtype="float32")[None]
    p = model.predict(x, verbose=0)[0]
    top = p.argsort()[::-1][:3]
    print(path)
    for i in top:
        print(f"  {labels[i]:45s} {p[i]:.1%}")
