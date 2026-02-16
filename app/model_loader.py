import joblib
import os
import numpy as np

MODEL_PATH = os.path.join("model", "model.pkl")

loaded = joblib.load(MODEL_PATH)
model = loaded["model"]
scaler = loaded["scaler"]


def predict(features: list):
    features_array = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features_array)

    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    return int(prediction), float(probability)
