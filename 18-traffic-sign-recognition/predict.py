import sys

import cv2
import tensorflow as tf

from signs import SIGN_NAMES
from train_utils import prep_frame

model = tf.keras.models.load_model("traffic_sign.keras")
for path in sys.argv[1:]:
    p = model.predict(prep_frame(cv2.imread(path))[None], verbose=0)[0]
    print(f"{path}: {SIGN_NAMES[p.argmax()]} ({p.max():.1%})")
