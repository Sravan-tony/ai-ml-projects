from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

IMG = 32
ROOT = Path("gtsrb")
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def prep(path):
    img = cv2.resize(cv2.imread(str(path)), (IMG, IMG))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) / 255.0


def load(csv):
    df = pd.read_csv(ROOT / csv)
    return np.array([prep(ROOT / p) for p in df["Path"]], np.float32), df["ClassId"].values


Xtr, ytr = load("Train.csv")
Xte, yte = load("Test.csv")
model = tf.keras.Sequential([
    layers.Input((IMG, IMG, 3)), layers.RandomRotation(0.05), layers.RandomZoom(0.1),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.BatchNormalization(),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(), layers.Dropout(0.2),
    layers.Conv2D(64, 3, padding="same", activation="relu"), layers.BatchNormalization(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(), layers.Dropout(0.3),
    layers.Flatten(), layers.Dense(256, activation="relu"), layers.Dropout(0.5),
    layers.Dense(43, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(Xtr, ytr, validation_split=0.1, epochs=20, batch_size=64,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
print("test accuracy:", model.evaluate(Xte, yte, verbose=0)[1])
model.save("traffic_sign.keras")
