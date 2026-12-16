import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras import layers

IMG = 224
kw = dict(validation_split=0.2, seed=3, image_size=(IMG, IMG), batch_size=16)
train = tf.keras.utils.image_dataset_from_directory("xray", subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory("xray", subset="validation", **kw)
classes = train.class_names

base = tf.keras.applications.DenseNet121(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
base.trainable = False
inp = layers.Input((IMG, IMG, 3))
x = layers.RandomRotation(0.05)(inp)
x = layers.RandomZoom(0.1)(x)
x = tf.keras.applications.densenet.preprocess_input(x)
x = layers.GlobalAveragePooling2D()(base(x, training=False))
out = layers.Dense(len(classes), activation="softmax")(layers.Dropout(0.3)(x))
model = tf.keras.Model(inp, out)
model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=10)
base.trainable = True
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=5,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

y_true = np.concatenate([y for _, y in val])
y_pred = model.predict(val, verbose=0).argmax(1)
print(classification_report(y_true, y_pred, target_names=classes))
model.save("xray_densenet.keras")
open("labels.txt", "w").write("\n".join(classes))
