
import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

NUM_SAMPLES = 1000
data = []

for _ in range(NUM_SAMPLES):

    temperature = np.random.normal(70, 15)
    vibration = np.random.normal(4, 2)
    current = np.random.normal(15, 5)
    voltage = np.random.normal(220, 10)
    rpm = np.random.normal(1500, 300)

    if temperature > 95:
        label = 2
    elif vibration > 7:
        label = 1
    elif rpm > 2200:
        label = 3
    elif voltage < 200 or current > 25:
        label = 4
    else:
        label = 0

    data.append([temperature, vibration, current, voltage, rpm, label])

df = pd.DataFrame(data, columns=["temperature","vibration","current","voltage","rpm","label"])
df.to_csv("data/sensor_data.csv", index=False)

print("Dataset generated")
