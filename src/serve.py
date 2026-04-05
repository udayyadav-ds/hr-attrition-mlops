from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(BASE_DIR, 'models', 'tuned_xgboost.pkl'))
with open(os.path.join(BASE_DIR, 'data', 'processed', 'selected_features.json')) as f:
    FEATURES = json.load(f)

app = FastAPI(title="HR Attrition Prediction API", version="1.0.0")

class EmployeeData(BaseModel):
    Age: int
    DailyRate: int
    DistanceFromHome: float
    Education: int
    EnvironmentSatisfaction: int
    Gender: str
    HourlyRate: int
    JobInvolvement: int
    JobLevel: int
    JobSatisfaction: int
    MaritalStatus: str
    MonthlyIncome: float
    MonthlyRate: int
    NumCompaniesWorked: int
    OverTime: str
    PercentSalaryHike: int
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int
    BusinessTravel: str
    Department: str
    EducationField: str
    JobRole: str

def preprocess_input(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    df['IncomePerYearExp'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)
    df['AvgSatisfaction']  = df[['JobSatisfaction','EnvironmentSatisfaction',
                                  'RelationshipSatisfaction','WorkLifeBalance']].mean(axis=1)
    df['TenureRatio']      = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
    df['PromotionLag']     = df['YearsSinceLastPromotion'] / (df['YearsInCurrentRole'] + 1)
    df['IncomeLevelRatio'] = df['MonthlyIncome'] / (df['JobLevel'] * 1000)
    for col in ['MonthlyIncome','TotalWorkingYears','YearsAtCompany','DistanceFromHome','IncomePerYearExp']:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in ['Gender', 'OverTime']:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])
    df = pd.get_dummies(df, columns=['BusinessTravel','Department','EducationField','JobRole','MaritalStatus'], drop_first=True)
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0
    return df[FEATURES]

@app.get("/")
def root():
    return {"message": "HR Attrition Prediction API", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None, "features_count": len(FEATURES)}

@app.get("/features")
def features():
    return {"features": FEATURES, "count": len(FEATURES)}

@app.post("/predict")
def predict(employee: EmployeeData):
    try:
        df = preprocess_input(employee.dict())
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0]
        return {
            "attrition": bool(prediction),
            "prediction": "Leave" if prediction == 1 else "Stay",
            "probability_leave": round(float(probability[1]), 4),
            "probability_stay":  round(float(probability[0]), 4),
            "risk_level": "High" if probability[1] > 0.7 else "Medium" if probability[1] > 0.4 else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
