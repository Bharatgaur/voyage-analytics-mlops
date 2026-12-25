# Voyage Analytics: MLOps Pipeline for Travel Data

> A machine learning system for flight price prediction, user gender classification and hotel recommendation, with experiment tracking, a REST API, a Docker image, and written Kubernetes, Airflow and Jenkins configuration. This README states what was run and what was only written.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Project Architecture](#project-architecture)
4. [What Was Run and What Was Not](#what-was-run-and-what-was-not)
5. [Dataset Description](#dataset-description)
6. [ML Models](#ml-models)
7. [API Documentation](#api-documentation)
8. [Installation & Setup](#installation--setup)
9. [Running the Project](#running-the-project)
10. [Docker Deployment](#docker-deployment)
11. [Kubernetes Deployment](#kubernetes-deployment)
12. [Apache Airflow](#apache-airflow)
13. [CI/CD with Jenkins](#cicd-with-jenkins)
14. [MLflow Experiment Tracking](#mlflow-experiment-tracking)
15. [Streamlit Web App](#streamlit-web-app)
16. [Project Structure](#project-structure)
17. [License](#license)

---

## Project Overview

This project takes a travel dataset from raw CSV files to a served model: data cleaning, feature engineering, model training, tracking, an API and a web app, plus the configuration files needed to deploy and automate it.

**Three ML tasks are solved:**
- **Regression:** predict flight prices from distance, time, class and agency
- **Classification:** predict user gender from travel behaviour
- **Recommendation:** suggest hotels with collaborative and content-based filtering

**Tools used:**

| Tool | Purpose |
|---|---|
| scikit-learn + XGBoost | Model development |
| MLflow | Experiment tracking and model versioning |
| Flask | REST API serving |
| Docker | Containerization |
| Kubernetes | Deployment manifests (Deployment, Service, autoscaler) |
| Apache Airflow | Workflow DAGs for data cleaning and retraining |
| Jenkins | CI/CD pipeline definition |
| Streamlit | Interactive web UI |
| pytest | 18 unit tests |

---

## Business Problem

Travel companies hold a lot of trip data but need answers to three questions:

1. **How much should this flight cost?** Pricing and customer expectations
2. **Who is this user?** Personalisation depends on demographic context
3. **Where should we recommend?** Hotel bookings rise when recommendations are relevant

This project builds data-driven answers to all three, and records honestly how good each answer is (see Known limitations).

---

## Project Architecture

```
Raw Data (CSV)
     │
     ▼
┌────────────────────────────┐
│  Data Pipeline             │  Airflow DAG defined: daily
│  - Load → Clean → Engineer │
│  - Validate → Store        │
└────────────┬───────────────┘
             │
             ▼
┌────────────────────────────┐
│  Model Training (MLflow)   │  Airflow DAG defined: weekly
│  - Regression (XGBoost)    │
│  - Classification (RF)     │
│  - Recommendation System   │
└────────────┬───────────────┘
             │
             ▼
┌────────────────────────────┐
│  Flask REST API            │  3 endpoints
│  /predict-flight-price     │
│  /predict-gender           │
│  /recommend-hotels         │
└────────────┬───────────────┘
             │
     ┌───────┴────────┐
     ▼                ▼
┌─────────┐    ┌──────────────┐
│ Docker  │    │  Streamlit   │
│Container│    │  Web App     │
└────┬────┘    └──────────────┘
     │
     ▼
┌────────────────────────────┐
│  Kubernetes manifest       │
│  - 3 replicas (default)    │
│  - Autoscaler: 2 to 10 pods│
│  - LoadBalancer service    │
└────────────────────────────┘
     │
     ▼
┌────────────────────────────┐
│  Jenkins pipeline          │
│  - Test → Build → Push     │
│  - Deploy → Smoke test     │
└────────────────────────────┘
```

---

## What Was Run and What Was Not

| Part | Status |
|---|---|
| Data processing, model training, MLflow tracking | Run locally |
| Flask API and Streamlit app | Run locally |
| pytest suite (18 tests) | Run locally |
| Docker image | Built; the container starts and serves the API |
| Kubernetes manifests | Written and reviewed; not run in production |
| Airflow DAGs | Written; the schedules have not been run |
| Jenkins pipeline | Written; not run against a Jenkins server |

---

## Dataset Description

| File | Rows | Columns | Description |
|---|---|---|---|
| `flights.csv` | 271,888 | 10 | Individual flight bookings |
| `hotels.csv` | 40,552 | 8 | Hotel stays linked to travel codes |
| `users.csv` | 1,340 | 5 | User profiles |

**Key columns:**
- `flights.csv`: `travelCode`, `userCode`, `from`, `to`, `flightType`, `price`, `time`, `distance`, `agency`, `date`
- `hotels.csv`: `travelCode`, `userCode`, `name`, `place`, `days`, `price`, `total`, `date`
- `users.csv`: `code`, `company`, `name`, `gender`, `age`

---

## ML Models

### A. Regression: Flight Price Prediction

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 258.03 | 214.96 | 0.4947 |
| Random Forest | 0.0146 | 0.0003 | 1.0000 |
| XGBoost | 5.65 | 3.90 | 0.9998 |

**Features used:** origin, destination, flight class, agency, distance, duration, month, day of week, weekend flag, speed, distance bucket

Random Forest and XGBoost score near-perfectly because of how the data is built (see Known limitations), not because they predict real prices.

### B. Classification: Gender Prediction

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.4278 | 0.4270 | 0.4278 | 0.4263 |
| Random Forest | 0.4944 | 0.4944 | 0.4944 | 0.4944 |

> Metrics re-measured on 15 Dec 2026 after removing a target-leakage feature (`price_per_km`) from training and from the API.

**Features used:** age, company, flight history aggregates, hotel booking aggregates

### C. Recommendation: Hotel Recommendation

- **Method:** hybrid (collaborative filtering + content-based filtering)
- **Collaborative:** user-item matrix with cosine similarity between users
- **Content-based:** hotel feature matrix (average price, average days, booking frequency)
- **Fallback:** popularity-based recommendations for new users (cold start)

### Known limitations

- **Flight prices look synthetic.** In the dataset, each (flightType, route, agency) combination has only 2 to 3 distinct prices, so price is almost a lookup table. R² near 1.0 reflects this structure, not real-world predictive power. A simple group-average baseline would score similarly.
- **The gender classifier is at chance level** (accuracy about 0.43 to 0.49 on two balanced classes). It is kept only to demonstrate the pipeline and should not be used for decisions.
- **The hotel recommender covers only 9 hotels.** Users who have booked nearly all of them receive a default list (score 0.0); personalised collaborative scores appear for users with fewer bookings (verified: user 1). There is no offline accuracy metric.
- **Target leakage was found and fixed.** A price-per-kilometre feature was derived from the target; it was removed from training and from the API.

---

## API Documentation

### Base URL: `http://localhost:5000`

The request and response bodies below show the format. The values are examples, not measured outputs.

---

### `GET /health`
Check API status.

**Response:**
```json
{
  "status": "healthy",
  "regression_model": true,
  "classification_model": true,
  "recommendation_model": true
}
```

---

### `POST /predict-flight-price`
Predict the price of a flight.

**Request:**
```json
{
  "from": "Recife (PE)",
  "to": "Florianopolis (SC)",
  "flightType": "firstClass",
  "agency": "FlyingDrops",
  "time": 1.76,
  "distance": 676.53,
  "month": 9,
  "dayofweek": 3,
  "is_weekend": 0
}
```

**Response:**
```json
{
  "predicted_price": 1423.56,
  "currency": "USD"
}
```

---

### `POST /predict-gender`
Predict user gender from travel behaviour. The model is at chance level (see Known limitations).

**Request:**
```json
{
  "age": 30,
  "company": "4You",
  "total_flights": 10,
  "avg_flight_price": 950.0,
  "total_flight_spend": 9500.0,
  "avg_distance": 700.0,
  "first_class_count": 3,
  "economic_count": 5,
  "premium_count": 2,
  "first_class_ratio": 0.3,
  "total_hotel_bookings": 8,
  "avg_hotel_price": 250.0,
  "total_hotel_spend": 5000.0,
  "avg_days_stayed": 3.5
}
```

**Response:**
```json
{
  "predicted_gender": "male",
  "confidence": 0.83
}
```

---

### `POST /recommend-hotels`
Get hotel recommendations for a user.

**Request:**
```json
{
  "user_code": 42,
  "method": "hybrid",
  "top_n": 5
}
```

**Response:**
```json
{
  "user_code": 42,
  "recommendations": [
    {"hotel_name": "Hotel K", "avg_price": 263.41, "avg_days": 2.5, "score": 0.87, "method": "hybrid"},
    ...
  ]
}
```

---

## Installation & Setup

### Prerequisites
- Anaconda (with Python 3.10)
- VS Code
- Docker & Docker Compose
- (Optional) kubectl + Minikube for Kubernetes
- (Optional) Airflow for workflow automation

### Step 1: Clone and set up

```bash
git clone https://github.com/Bharatgaur/voyage-analytics-mlops.git
cd voyage-analytics-mlops

# Create an Anaconda virtual environment
conda create -n voyage_mlops python=3.10 -y
conda activate voyage_mlops

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Train models

```bash
python src/model_training.py
```

This will:
- Process all three datasets
- Train all 5 models (Linear Regression, RF Regressor, XGBoost, Logistic Regression, RF Classifier)
- Build the recommendation system
- Log all experiments to MLflow
- Save all models to the `models` directory

---

## Running the Project

### Flask API

```bash
python api/app.py
# API available at http://localhost:5000
```

Test it:
```bash
curl -X POST http://localhost:5000/predict-flight-price \
  -H "Content-Type: application/json" \
  -d '{"from":"Recife (PE)","to":"Florianopolis (SC)","flightType":"firstClass","agency":"FlyingDrops","time":1.76,"distance":676.53,"month":9,"dayofweek":3,"is_weekend":0}'
```

### Streamlit App

```bash
streamlit run streamlit_app/app.py
# App available at http://localhost:8501
```

### Run Unit Tests

```bash
pytest tests/ -v --cov=src
```

### View MLflow UI

```bash
mlflow ui --backend-store-uri file://./mlruns --port 5001
# Dashboard at http://localhost:5001 (the API uses port 5000)
```

---

## Docker Deployment

### Build Image

```bash
docker build -t travel-ml-project:latest .
```

### Run Flask API

```bash
docker run -p 5000:5000 \
  -e APP_MODE=api \
  -v $(pwd)/models:/app/models \
  travel-ml-project:latest
```

### Run Streamlit App

```bash
docker run -p 8501:8501 \
  -e APP_MODE=streamlit \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  travel-ml-project:latest
```

### Full Stack with Docker Compose

```bash
cd docker
docker-compose up --build
```

Services started:
- Flask API at `http://localhost:5000`
- Streamlit at `http://localhost:8501`
- MLflow UI at `http://localhost:5001`

---

## Kubernetes Deployment

These manifests were written and reviewed; they have not been run in production.

```bash
# Start Minikube (local)
minikube start --cpus=2 --memory=4096

# Load local image
minikube image load travel-ml-project:latest

# Deploy
kubectl apply -f kubernetes/deployment.yaml

# Check status
kubectl get pods
kubectl get services

# Get external URL (Minikube)
minikube service travel-ml-api-service --url

# Scale manually
kubectl scale deployment travel-ml-api --replicas=5

# View autoscaler status
kubectl get hpa
```

The manifest defines a Horizontal Pod Autoscaler that scales between 2 and 10 pods on CPU and memory use. The models folder must be present in the pod; check the model files in the pod after every deploy.

---

## Apache Airflow

The DAGs were written but their schedules have not been run.

```bash
pip install apache-airflow

# Initialize DB
airflow db init

# Start services
airflow webserver --port 8080 &
airflow scheduler &

# Copy DAG file
cp airflow/dags/travel_ml_pipeline.py ~/airflow/dags/

# UI at http://localhost:8080
```

**DAGs defined:**
- `travel_data_pipeline`: daily; load, clean, validate, EDA report
- `travel_model_training_dag`: weekly; retrain all models, evaluate, deploy

---

## CI/CD with Jenkins

The pipeline is defined in `jenkins/Jenkinsfile`; it has not been run against a Jenkins server.

1. Install Jenkins and the required plugins: Pipeline, Docker, Kubernetes, Git
2. Create a new Pipeline job pointing to this repository
3. Set `Jenkinsfile` as the pipeline script path
4. Add credentials: `dockerhub-credentials`, `kubeconfig`
5. Push to the `main` branch to trigger the pipeline

**Pipeline stages:**
```
Checkout → Setup Python → Code Quality → Unit Tests →
Model Training (main only) → Docker Build → Docker Push →
Kubernetes Deploy → Smoke Test
```

---

## MLflow Experiment Tracking

View all experiments:
```bash
mlflow ui --backend-store-uri file://./mlruns --port 5001
```

**Experiments tracked:**
- `flight_price_regression`: 3 model runs with RMSE, MAE and R² metrics
- `gender_classification`: 2 model runs with accuracy, precision, recall and F1
- `hotel_recommendation`: 1 run with a matrix density metric

---

## Streamlit Web App

The Streamlit app has 4 pages:

| Page | Description |
|---|---|
| Overview & EDA | Dataset summary, price distributions, user demographics |
| Flight Price Predictor | Interactive form, API prediction and gauge chart |
| Hotel Recommender | User-based recommendations with price comparison |
| Analytics Dashboard | Filtered trends, heatmaps, route analysis |

---

## Project Structure

```
voyage-analytics-mlops/
│
├── data/
│   ├── flights.csv
│   ├── hotels.csv
│   └── users.csv
│
├── src/
│   ├── data_processing.py   ← Load, clean, engineer, encode
│   ├── model_training.py    ← Train all 3 model types + MLflow
│   └── utils.py             ← Metrics, model save/load, helpers
│
├── api/
│   └── app.py               ← Flask REST API (3 endpoints)
│
├── streamlit_app/
│   └── app.py               ← Streamlit web UI
│
├── airflow/
│   └── dags/
│       └── travel_ml_pipeline.py  ← 2 DAGs
│
├── jenkins/
│   └── Jenkinsfile          ← CI/CD pipeline script
│
├── kubernetes/
│   └── deployment.yaml      ← Deployment + Service + autoscaler
│
├── docker/
│   ├── entrypoint.sh        ← Container startup script
│   └── docker-compose.yml   ← Full stack for local development
│
├── tests/
│   └── test_pipeline.py     ← Unit tests (pytest)
│
├── models/                  ← Saved models (generated after training)
├── mlruns/                  ← MLflow tracking data (generated)
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## License

MIT License. Free to use, modify and distribute. See the `LICENSE` file.
