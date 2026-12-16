import pathlib

import tensorflow as tf
from tensorflow.keras import layers

from features import spectrogram

DATA = pathlib.Path("data/mini_speech_commands")
if not DATA.exists():
    tf.keras.utils.get_file("mini_speech_commands.zip",
                            "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
                            extract=True, cache_dir=".", cache_subdir="data")
train, val = tf.keras.utils.audio_dataset_from_directory(DATA, batch_size=64, validation_split=0.2, seed=0,
                                                         output_sequence_length=16000, subset="both")
labels = [n for n in train.class_names]
to_spec = lambda a, l: (spectrogram(tf.squeeze(a, -1)), l)
train = train.map(to_spec, tf.data.AUTOTUNE).cache().shuffle(1000).prefetch(2)
val = val.map(to_spec, tf.data.AUTOTUNE).cache().prefetch(2)
shape = next(iter(train))[0].shape[1:]
norm = layers.Normalization()
norm.adapt(train.map(lambda x, _: x))
model = tf.keras.Sequential([
    layers.Input(shape), layers.Resizing(48, 48), norm,
    layers.Conv2D(32, 3, activation="relu"), layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(), layers.Dropout(0.25), layers.Flatten(),
    layers.Dense(128, activation="relu"), layers.Dropout(0.5), layers.Dense(len(labels)),
])
model.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=20,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
model.save("speech_cnn.keras")
open("labels.txt", "w").write("\n".join(labels))
