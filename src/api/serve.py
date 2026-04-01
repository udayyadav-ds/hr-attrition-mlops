from fastapi import FastAPI
import joblib
import numpy as np

# load trained model
model = joblib.load("models/best_model.pkl")

app = FastAPI(title="ML Prediction API")

@app.get("/")
def home():
    return {"message": "ML Model API Running"}

@app.post("/predict")
def predict(data: list):
    
    features = np.array(data).reshape(1, -1)
    prediction = model.predict(features)

    return {"prediction": int(prediction[0])}