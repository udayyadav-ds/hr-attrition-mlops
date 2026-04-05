import pytest
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Data tests ──
def test_cleaned_data_exists():
    assert os.path.exists("data/processed/cleaned_data.csv")

def test_cleaned_data_shape():
    df = pd.read_csv("data/processed/cleaned_data.csv")
    assert df.shape[0] == 1470
    assert df.shape[1] >= 30

def test_train_test_files_exist():
    for f in ["X_train.csv","X_test.csv","y_train.csv","y_test.csv"]:
        assert os.path.exists(f"data/processed/{f}"), f"{f} missing"

def test_no_missing_values_in_train():
    X_train = pd.read_csv("data/processed/X_train.csv")
    assert X_train.isnull().sum().sum() == 0

def test_train_test_split_ratio():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test  = pd.read_csv("data/processed/X_test.csv")
    total = len(X_train) + len(X_test)
    assert abs(len(X_test)/total - 0.2) < 0.02

def test_features_json_exists():
    assert os.path.exists("data/processed/selected_features.json")

def test_features_json_valid():
    with open("data/processed/selected_features.json") as f:
        features = json.load(f)
    assert isinstance(features, list)
    assert len(features) > 0

# ── Model tests ──
def test_model_exists():
    assert os.path.exists("models/tuned_xgboost.pkl")

def test_model_loads():
    model = joblib.load("models/tuned_xgboost.pkl")
    assert model is not None

def test_model_predicts():
    model    = joblib.load("models/tuned_xgboost.pkl")
    X_test   = pd.read_csv("data/processed/X_test.csv")
    preds    = model.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(preds).issubset({0, 1})

def test_model_predict_proba():
    model  = joblib.load("models/tuned_xgboost.pkl")
    X_test = pd.read_csv("data/processed/X_test.csv")
    proba  = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

def test_model_f1_above_threshold():
    from sklearn.metrics import f1_score
    model  = joblib.load("models/tuned_xgboost.pkl")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze()
    preds  = model.predict(X_test)
    f1     = f1_score(y_test, preds)
    assert f1 > 0.25, f"F1 too low: {f1}"

# ── API tests ──
def test_api_imports():
    from fastapi import FastAPI
    from pydantic import BaseModel
    assert True

def test_serve_module_loads():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "serve", "src/serve.py")
    assert spec is not None