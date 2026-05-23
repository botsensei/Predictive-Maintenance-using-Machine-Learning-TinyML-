
# Predictive Maintenance TinyML MVP

## Overview
Neural network-based predictive maintenance system using TensorFlow Lite.

## Features
- ML pipeline
- TensorFlow training
- TinyML inference
- Scikit preprocessing

## Run

```bash
pip install -r requirements.txt
python src/generate_sensor_data.py
python src/train_tinyml_model.py
python src/tinyml_inference.py
```

## Important
Uses trained neural network + TensorFlow Lite (NOT if-else logic)
