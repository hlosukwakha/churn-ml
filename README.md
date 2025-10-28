# 🧠 Churn Prediction ML Project

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)  
_A full end-to-end churn prediction pipeline using open-source cloud-native tools._

---

## 📰 Overview

Customer churn — when users stop using a product or service — is one of the biggest challenges in subscription-based businesses.  
This project demonstrates a **complete churn prediction system** built entirely with open-source technologies. It covers data ingestion, preprocessing, model training, experiment tracking, and visualization in a clean, reproducible, containerized architecture.

The project shows how to design **AI pipelines that are modular, explainable, and production-ready**, combining Machine Learning (ML), data storage, and observability tooling.

---

## 🎯 Problem Statement

Companies lose significant revenue when customers churn without early warning. Predicting which customers are likely to churn allows businesses to take proactive retention actions (e.g., personalized offers, outreach, or product improvements).

This project builds and deploys a model that:
- Analyzes customer behavior patterns
- Learns from historical churn data
- Predicts the probability of churn for each customer

---

## ⚙️ How to Clone and Run the Project

### 1️⃣ Clone the repository
```bash
git clone https://github.com/hlosukwakha/churn-ml.git
cd churn-ml
```

### 2️⃣ Build and start the containers
```bash
docker compose build --no-cache
docker compose up
```

### 3️⃣ Access the system
- **Streamlit Dashboard:** [http://localhost:8501](http://localhost:8501)
- **MLflow UI:** [http://localhost:5001](http://localhost:5001)
- **MinIO Console:** [http://localhost:9001](http://localhost:9001)

### 4️⃣ (Optional) Create MinIO bucket
Visit the MinIO Console → “Create Bucket” → Name it `mlflow` (used for artifact storage).

---

## 🧰 Technology Stack

| Component | Technology | Purpose |
|------------|-------------|----------|
| **Data Storage** | [MinIO](https://min.io/) | Acts as an open-source S3-compatible object store for raw, processed, and model data |
| **Experiment Tracking** | [MLflow](https://mlflow.org/) | Tracks experiments, metrics, parameters, and model versions |
| **Model Training** | [scikit-learn](https://scikit-learn.org/) | Core ML library for feature engineering and classification |
| **Web Dashboard** | [Streamlit](https://streamlit.io/) | Interactive UI to visualize model performance and make predictions |
| **Data Manipulation** | [pandas](https://pandas.pydata.org/) | Cleans and structures tabular data |
| **Containerization** | [Docker](https://www.docker.com/) | Encapsulates each service (MLflow, MinIO, Streamlit, training pipeline) into reproducible containers |
| **Artifact Logging** | [boto3](https://boto3.amazonaws.com/) | Allows MLflow to upload model artifacts to MinIO |
| **Data Format** | [Apache Parquet](https://parquet.apache.org/) | Efficient columnar storage for tabular data via PyArrow |

---

## 📊 Dataset Description

**Source:** [IBM Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)

This dataset contains information about a fictional telecom company’s customers and their interactions, services, and subscription status.  
Key attributes include:
- `tenure`: number of months with the company  
- `Contract`, `PaymentMethod`, `InternetService`: categorical features describing customer behavior  
- `MonthlyCharges`, `TotalCharges`: billing information  
- `Churn`: the target variable (Yes/No)

The goal is to predict the likelihood that a customer will churn based on these variables.

---

## 👥 Who Can Benefit

- **Data Scientists & Engineers:** Learn how to structure and containerize full ML workflows.  
- **Students:** Explore MLOps principles with a real-world project setup.  
- **Startups & SMEs:** Prototype churn analytics using fully open-source, cloud-ready tools.  
- **Researchers:** Extend the project for fairness, explainability, or feature engineering experiments.  

---

## 🧾 Badge

![Churn Prediction](https://img.shields.io/badge/Churn%20Prediction-AI%20Pipeline-blueviolet?style=for-the-badge&logo=python)

---

> _Created with ❤️ by the Author — demonstrating how open AI infrastructure can empower predictive analytics for everyone._
