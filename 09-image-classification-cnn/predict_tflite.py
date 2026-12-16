"""Runs on Raspberry Pi with only `pip install tflite-runtime pillow numpy`."""
import sys

import numpy as np
from PIL import Image

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

it = Interpreter("classifier.tflite")
it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
labels = open("labels.txt").read().split("\n")
h, w = inp["shape"][1:3]
for path in sys.argv[1:]:
    x = np.asarray(Image.open(path).convert("RGB").resize((w, h)), dtype=np.float32)[None]
    it.set_tensor(inp["index"], x)
    it.invoke()
    p = it.get_tensor(out["index"])[0]
    print(f"{path}: {labels[p.argmax()]} ({p.max():.1%})")
