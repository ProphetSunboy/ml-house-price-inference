# ML House Price Prediction System

## Project Overview

This project implements an end-to-end machine learning system for predicting house prices. 
It includes model training, inference via FastAPI, data drift monitoring, and Docker-based deployment. 
The focus is on building a reproducible, production-ready ML pipeline.

## Problem Statement

Machine learning models degrade over time due to changes in incoming data, causing predictions to become unreliable.
This project demonstrates how to build a production-ready ML system that:
- serves predictions via a robust FastAPI API
- validates incoming data to prevent errors
- monitors data drift between training and inference data to maintain model performance

## Solution Architecture

The system consists of the following components:
1. Offline model training using scikit-learn pipelines to ensure reproducibility
2. Inference service implemented with FastAPI to expose model predictions via API
3. Data drift monitoring using Evidently to detect shifts in data distributions
4. Containerized deployment with Docker to ensure reproducibility and easy deployment

## Project Structure

```bash
ml_project/
├── data/ # Training and inference datasets
├── models/ # Trained model artifacts (e.g., model.pkl)
├── train.py # Model training script
├── api.py # FastAPI inference service
├── monitor.py # Data drift monitoring script using Evidently
├── requirements.txt # Python dependencies
├── Dockerfile # Docker configuration to containerize the service
└── README.md # Project documentation
```


## Model & Data

The model is trained on the House Prices dataset, and a scikit-learn Pipeline is used to ensure consistent preprocessing during both training and inference. 
The goal of this project is not to maximize model accuracy, but to demonstrate a reproducible, production-ready ML workflow, ensuring robustness across environments.

## Inference API

The trained model is served via a FastAPI application, which validates incoming JSON data using Pydantic models and returns model predictions. 
Swagger UI is available at `/docs` for easy interaction with the API.

## Data Drift Monitoring

Data drift monitoring is implemented using the Evidently library. 
The system compares training data with incoming inference data to detect shifts in feature distributions. 
Features that are missing entirely from either dataset are explicitly excluded from drift analysis to maintain accuracy.

## Dockerization

The inference service is containerized using Docker to ensure reproducible deployment across different environments. 
The Docker image runs the FastAPI application and exposes the inference endpoint at port 8000. 
The container was validated on Windows 11 due to WSL2 compatibility requirements, but should work on other platforms with Docker installed.

## How to Run

### Build Docker image

```bash
docker build -t ml-api .
```

### Run container
```bash
docker run -p 8000:8000 ml-api
```

### Open in browser:
```bash
http://localhost:8000/docs

```

## Key Engineering Decisions

- Used scikit-learn Pipelines to ensure consistency and avoid preprocessing mismatches between training and inference.

- Explicitly validated input schema in the API using Pydantic to prevent errors caused by malformed data.

- Implemented data drift detection using Evidently instead of solely relying on model metrics, ensuring long-term model stability.

- Fixed dependency versions in requirements.txt to guarantee environment reproducibility.

- Containerized inference service using Docker for scalable and reproducible deployment.