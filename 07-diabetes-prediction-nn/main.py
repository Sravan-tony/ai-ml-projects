import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

COLS = ["pregnancies", "glucose", "bp", "skin", "insulin", "bmi", "pedigree", "age", "outcome"]
df = pd.read_csv("diabetes.csv", names=COLS, header=None, comment="#")
if not str(df.iloc[0, 0]).replace(".", "").isdigit():   # file had a header row
    df = df.iloc[1:].astype(float)
for c in ["glucose", "bp", "skin", "insulin", "bmi"]:     # 0 means missing
    df[c] = df[c].replace(0, np.nan).fillna(df[c].median())

X, y = df.drop(columns="outcome").values, df["outcome"].values.astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(Xtr)
Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

model = tf.keras.Sequential([
    tf.keras.layers.Input((8,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile("adam", "binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
weights = dict(enumerate(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)))
model.fit(Xtr, ytr, validation_split=0.2, epochs=200, batch_size=16, class_weight=weights, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)])
pred = (model.predict(Xte, verbose=0).ravel() > 0.5).astype(int)
print(confusion_matrix(yte, pred))
print(classification_report(yte, pred, target_names=["healthy", "diabetic"]))
model.save("diabetes_nn.keras")
