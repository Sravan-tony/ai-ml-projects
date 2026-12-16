import tensorflow as tf
from tensorflow.keras import layers

IMG = 224
kw = dict(validation_split=0.2, seed=7, image_size=(IMG, IMG), batch_size=32)
train = tf.keras.utils.image_dataset_from_directory("plantvillage", subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory("plantvillage", subset="validation", **kw)
classes = train.class_names

base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
inp = layers.Input((IMG, IMG, 3))
x = layers.RandomFlip("horizontal_and_vertical")(inp)
x = layers.RandomRotation(0.15)(x)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = layers.GlobalAveragePooling2D()(base(x, training=False))
out = layers.Dense(len(classes), activation="softmax")(layers.Dropout(0.3)(x))
model = tf.keras.Model(inp, out)

model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train.prefetch(2), validation_data=val, epochs=8)

base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train.prefetch(2), validation_data=val, epochs=8,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
model.save("leaf_disease.keras")
open("labels.txt", "w").write("\n".join(classes))
