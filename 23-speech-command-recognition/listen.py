import numpy as np
import sounddevice as sd
import tensorflow as tf

from features import spectrogram

model = tf.keras.models.load_model("speech_cnn.keras")
labels = open("labels.txt").read().split()
buf = np.zeros(16000, np.float32)
print("Say: " + ", ".join(labels))


def callback(indata, frames, t, status):
    global buf
    buf = np.roll(buf, -frames)
    buf[-frames:] = indata[:, 0]


with sd.InputStream(samplerate=16000, channels=1, blocksize=4000, callback=callback):
    last = None
    while True:
        sd.sleep(250)
        if np.abs(buf).max() < 0.05:                     # silence
            last = None
            continue
        p = tf.nn.softmax(model(spectrogram(tf.constant(buf))[None], training=False))[0].numpy()
        word = labels[p.argmax()]
        if p.max() > 0.8 and word != last:
            print(f"{word}  ({p.max():.0%})")
            last = word
