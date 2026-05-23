Predictive Maintenance using Machine Learning (TinyML)

This project demonstrates a predictive maintenance system using machine learning.  
It simulates industrial sensor data and trains a neural network to predict machine faults.

The trained model is also converted into **TensorFlow Lite (TinyML format)** for lightweight deployment.

 Objective

To predict machine conditions based on sensor readings such as:
- Temperature
- Vibration
- Current
- Voltage
- RPM

The system classifies machine state into different fault categories.

## ⚙️ Features
Synthetic industrial sensor data generation  
Machine learning model (Neural Network)  
Data preprocessing using StandardScaler  
Model evaluation  
TensorFlow Lite conversion (TinyML)  
Real-time prediction demo  
Machine Learning Model

A simple feedforward neural network is used:

- Input layer: 5 features  
- Hidden layer 1: 16 neurons (ReLU)  
- Hidden layer 2: 8 neurons (ReLU)  
- Output layer: 5 classes (Softmax)



Output Classes

The model predicts one of the following:

- Normal Operation  
- Bearing Failure  
- Overheating  
- Mechanical Imbalance  
- Electrical Fault  



 📁 Project Structure

src/
 ├── generate_data.py   # Generates synthetic sensor data
 ├── train_model.py     # Trains ML model and converts to TFLite
 ├── inference.py       # Runs predictions on new data

data/
 └── sensor_data.csv

models/
 ├── model.tflite
 ├── model.keras
 └── scaler.pkl
