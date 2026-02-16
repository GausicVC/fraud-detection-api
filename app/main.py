from fastapi import FastAPI
from app.schemas import Transaction
from app.model_loader import predict
import logging
import time

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Fraud Detection API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def fraud_predict(transaction: Transaction):
    start_time = time.time()

    prediction, probability = predict(transaction.features)

    latency = round((time.time() - start_time) * 1000, 2)

    logging.info(
        f"Prediction: {prediction}, Probability: {probability:.4f}, Latency: {latency}ms"
    )

    return {
        "fraud": prediction,
        "fraud_probability": probability,
        "latency_ms": latency
    }
