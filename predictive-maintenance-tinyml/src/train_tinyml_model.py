
import pandas as pd
import numpy as np
import tensorflow as tf
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/sensor_data.csv")

X = df[["temperature","vibration","current","voltage","rpm"]]
y = df["label"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(5,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(5, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=25, batch_size=16, validation_split=0.2)

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)

model.save("models/predictive_model.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite = converter.convert()

open("models/predictive_model.tflite","wb").write(tflite)

print("Saved model + TFLite")
