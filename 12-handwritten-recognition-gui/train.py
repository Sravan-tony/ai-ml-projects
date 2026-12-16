import tensorflow as tf
from tensorflow.keras import layers

(xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
xtr, xte = xtr[..., None] / 255.0, xte[..., None] / 255.0
model = tf.keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.RandomRotation(0.08), layers.RandomZoom(0.1), layers.RandomTranslation(0.1, 0.1),
    layers.Conv2D(32, 3, activation="relu"), layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(), layers.Dropout(0.4), layers.Dense(128, activation="relu"), layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(xtr, ytr, epochs=8, batch_size=128, validation_data=(xte, yte))
model.save("char_cnn.keras")
