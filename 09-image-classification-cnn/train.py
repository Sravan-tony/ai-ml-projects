import sys

import tensorflow as tf
from tensorflow.keras import layers

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
IMG = 128
kw = dict(validation_split=0.2, seed=42, image_size=(IMG, IMG), batch_size=32)
train = tf.keras.utils.image_dataset_from_directory(DATA, subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory(DATA, subset="validation", **kw)
classes = train.class_names

model = tf.keras.Sequential([
    layers.Input((IMG, IMG, 3)),
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1),
    layers.Rescaling(1 / 255),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
    layers.GlobalAveragePooling2D(), layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(classes), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train.prefetch(2), validation_data=val, epochs=30,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
model.save("classifier.keras")
open("labels.txt", "w").write("\n".join(classes))

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
open("classifier.tflite", "wb").write(conv.convert())
print("saved classifier.keras + classifier.tflite")
