# 🚀 Real-Time Fraud Detection API

**Live Demo:** [https://your-render-url.onrender.com/docs](https://fraud-detection-api-01k8.onrender.com/docs)

A production-ready machine learning API for detecting fraudulent financial transactions in real-time. Built with FastAPI, containerized with Docker, and deployed on Render.

---

## 📌 Overview

This project implements an end-to-end fraud detection system:

- Data preprocessing pipeline
- Model training (Scikit-Learn)
- Model serialization (`.pkl`)
- REST API with FastAPI
- Docker containerization
- Cloud deployment on Render
- Production-ready inference endpoint

The system trains an XGBoost classifier on an imbalanced credit card
fraud dataset and exposes a REST API for real-time inference.

---

## 🏗 Architecture


- Model loaded at startup
- JSON request validation using Pydantic
- Health check endpoint for monitoring
- Containerized with Docker
- Cloud deployment with public URL

---

## ⚙️ Tech Stack

- Python
- FastAPI
- Scikit-Learn
- Docker
- Uvicorn
- Render (Cloud deployment)

---

## 📡 API Endpoints

### 1. POST `/predict`

**Request body (JSON):**

```json
{
  "features": [0.0, -1.35, -0.07, 2.53, 1.37, -0.33, 0.46, 0.23, 0.09, 0.36, 0.09, -0.55, -0.61, -0.99, -0.31, 1.46, -0.47, 0.20, 0.02, 0.40, 0.25, -0.01, 0.27, -0.11, 0.06, 0.12, -0.18, 0.13, -0.02, 0.04]
}

---

## Model Performance

- ROC-AUC: 0.96
- Optimized for class imbalance
- Stratified train/test split

---

## How to Train

```bash
python src/train.py
