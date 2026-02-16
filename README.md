# Real-Time Fraud Detection API

## Overview

This project implements a production-style machine learning system
for real-time fraud detection.

The system trains an XGBoost classifier on an imbalanced credit card
fraud dataset and exposes a REST API for real-time inference.

---

## Architecture

Client → FastAPI → XGBoost Model → Prediction  
Containerized using Docker  
Deployed on AWS EC2

---

## Tech Stack

- Python
- XGBoost
- FastAPI
- Docker
- AWS EC2
- Pytest

---

## Model Performance

- ROC-AUC: 0.96
- Optimized for class imbalance
- Stratified train/test split

---

## How to Train

```bash
python src/train.py
