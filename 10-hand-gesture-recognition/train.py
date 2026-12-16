import tensorflow as tf
from tensorflow.keras import layers

kw = dict(validation_split=0.2, seed=1, image_size=(64, 64), color_mode="grayscale", batch_size=32)
train = tf.keras.utils.image_dataset_from_directory("gestures", subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory("gestures", subset="validation", **kw)
model = tf.keras.Sequential([
    layers.Input((64, 64, 1)), layers.Rescaling(1 / 255),
    layers.RandomRotation(0.08), layers.RandomZoom(0.1),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(), layers.Dropout(0.5), layers.Dense(128, activation="relu"),
    layers.Dense(len(train.class_names), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=25,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
model.save("gesture_cnn.keras")
open("labels.txt", "w").write("\n".join(train.class_names))
