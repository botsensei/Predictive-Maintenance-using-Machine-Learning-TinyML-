
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib

df = pd.read_csv("data/sensor_data.csv")

X = df[["temperature","vibration","current","voltage","rpm"]]

scaler = joblib.load("models/scaler.pkl")

sample = np.array([[105,5,18,215,1600]])
sample_scaled = scaler.transform(sample)

interpreter = tf.lite.Interpreter(model_path="models/predictive_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

interpreter.set_tensor(input_details[0]['index'], sample_scaled.astype(np.float32))
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])
pred = np.argmax(output)

labels = {
0:"Normal Operation",
1:"Bearing Failure",
2:"Overheating",
3:"Mechanical Imbalance",
4:"Electrical Fault"
}

print("Predicted:", labels[pred])
