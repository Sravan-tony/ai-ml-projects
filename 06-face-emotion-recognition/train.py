import tensorflow as tf
from tensorflow.keras import layers, models

IMG, BATCH = 48, 64
train = tf.keras.utils.image_dataset_from_directory("fer2013/train", color_mode="grayscale",
                                                    image_size=(IMG, IMG), batch_size=BATCH)
test = tf.keras.utils.image_dataset_from_directory("fer2013/test", color_mode="grayscale",
                                                   image_size=(IMG, IMG), batch_size=BATCH)
print("classes:", train.class_names)
aug = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1)])


def block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return layers.Dropout(0.25)(layers.MaxPooling2D()(x))


inp = layers.Input((IMG, IMG, 1))
x = layers.Rescaling(1 / 255)(aug(inp))
for f in (32, 64, 128, 256):
    x = block(x, f)
x = layers.Dropout(0.5)(layers.Dense(256, activation="relu")(layers.Flatten()(x)))
out = layers.Dense(len(train.class_names), activation="softmax")(x)
model = models.Model(inp, out)
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train.prefetch(2), validation_data=test, epochs=40,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(patience=3)])
model.save("emotion_cnn.keras")
open("labels.txt", "w").write("\n".join(train.class_names))
