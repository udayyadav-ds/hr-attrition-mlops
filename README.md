# HR Attrition MLOps Pipeline

An end-to-end machine learning pipeline predicting employee attrition, built with production MLOps practices.

## Project Overview

This project demonstrates a complete ML lifecycle — from raw data to a deployed, monitored API — using industry-standard tools.

**Dataset:** IBM HR Analytics Employee Attrition (1470 employees, 35 features)  
**Problem:** Binary classification — predict whether an employee will leave  
**Model:** XGBoost with Optuna hyperparameter tuning

## Pipeline Architecture## Tech Stack

| Category | Tools |
|---|---|
| Data Processing | Pandas, NumPy, Scikit-learn |
| Modeling | XGBoost, Scikit-learn |
| Experiment Tracking | MLflow |
| Hyperparameter Tuning | Optuna |
| Data Version Control | DVC |
| API Serving | FastAPI, Uvicorn |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Monitoring | Evidently |
| Explainability | SHAP |

## Project Structurer-attrition-mlops/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned, engineered, split data
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_training.ipynb       # Model training + bias/variance analysis
│   ├── 04_optuna_tuning.ipynb  # Hyperparameter optimization
│   └── 05_mlflow.ipynb         # Experiment tracking
├── src/
│   ├── preprocess.py           # Data preprocessing pipeline
│   ├── train.py                # Model training script
│   ├── evaluate.py             # Model evaluation
│   └── serve.py                # FastAPI application
├── models/                     # Saved models + metrics
├── tests/                      # Unit + integration tests
├── monitoring/                 # Evidently monitoring reports
├── .github/workflows/          # GitHub Actions CI/CD
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml                    # DVC pipeline definition
└── requirements.txt## Notebooks Walkthrough

| Notebook | What it covers |
|---|---|
| `01_eda.ipynb` | Data loading, cleaning, missing values, distributions, correlation |
| `02_feature_engineering.ipynb` | Feature creation, encoding, log transforms, scaling, selection |
| `03_training.ipynb` | 6 models, 5-fold CV, learning curves, bias-variance analysis |
| `04_optuna_tuning.ipynb` | 100-trial Bayesian optimization with XGBoost |
| `05_mlflow.ipynb` | Experiment logging, model registry, run comparison |

## Key ML Concepts Demonstrated

- **Feature Engineering** — 5 domain-driven features (TenureRatio, PromotionLag, AvgSatisfaction etc.)
- **Class Imbalance Handling** — scale_pos_weight, stratified splits
- **Bias-Variance Analysis** — Learning curves, validation curves, explicit gap calculation
- **Cross Validation** — StratifiedKFold to prevent data leakage
- **Experiment Tracking** — All runs logged to MLflow with params, metrics, artifacts
- **Data Versioning** — DVC tracks data and model files separately from code

## Quick Start

### Run Locally
```bash
git clone https://github.com/udayyadav-ds/hr-attrition-mlops.git
cd hr-attrition-mlops
pip install -r requirements.txt
python setup_data.py
uvicorn src.serve:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the interactive API.

### Run with Docker
```bash
docker-compose up
```

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/features` | GET | List model features |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |

### Sample Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 28,
    "MonthlyIncome": 3500,
    "OverTime": "Yes",
    "JobSatisfaction": 1,
    "YearsAtCompany": 1,
    ...
  }'
```

Response:
```json
{
  "attrition": true,
  "prediction": "Leave",
  "probability_leave": 0.74,
  "probability_stay": 0.26,
  "risk_level": "High"
}
```

## CI/CD Pipeline

Every push to `main` triggers:
1. **Test job** — runs pytest suite (data integrity, model performance, API imports)
2. **Docker job** — builds image and tests containerized API health check

## Model Performance

| Metric | Value |
|---|---|
| Test F1 | 0.39 |
| AUC-ROC | 0.68 |
| Train F1 | 0.51 |

> Note: F1 reflects the genuine difficulty of the minority class (16% attrition rate). AUC-ROC shows strong discriminative ability. The focus of this project is the MLOps infrastructure, not maximizing a single metric.

## MLflow Tracking
```bash
mlflow ui --backend-store-uri mlruns
```

Open `http://localhost:5000` to compare all experiment runs.

## Author

**Uday Yadav**  
Final Year B.Tech CS | RGPV Bhopal  
[GitHub](https://github.com/udayyadav-ds) | [LinkedIn](https://linkedin.com/in/udayyadav-ds)