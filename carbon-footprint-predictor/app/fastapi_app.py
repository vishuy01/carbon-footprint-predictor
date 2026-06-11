"""
fastapi_app.py
REST API for Carbon Footprint Predictor.

Endpoints:
  POST /predict          — predict CO2 for a single transaction
  POST /predict/batch    — predict CO2 for multiple transactions
  GET  /categories       — list supported merchant categories
  GET  /health           — health check

Run with:
  uvicorn app.fastapi_app:app --reload --port 8000
"""

import os, json, pickle, numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

# ── model paths ────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "..", "models")

def _load(name):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)

clf_pipeline = _load("clf_pipeline.pkl")
co2_regressor= _load("co2_regressor.pkl")
cat_encoder  = _load("cat_encoder.pkl")
pm_encoder   = _load("pm_encoder.pkl")
tt_encoder   = _load("tt_encoder.pkl")
label_enc    = _load("label_encoder.pkl")

with open(os.path.join(MODEL_DIR, "co2_factors.json")) as f:
    CO2_FACTORS: dict = json.load(f)

FEATURES = [
    "amount_inr", "log_amount", "cat_encoded",
    "pm_encoded", "tt_encoded", "co2_factor", "expected_co2",
]

PAYMENT_MODES     = ["UPI", "Net Banking", "Credit Card", "Debit Card", "Wallet"]
TRANSACTION_TYPES = ["debit", "credit"]

# ── FastAPI app ────────────────────────────────────────────────────
app = FastAPI(
    title="Carbon Footprint Predictor API",
    description="Predict CO₂ emissions from bank transactions using NLP + ML",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── schemas ────────────────────────────────────────────────────────
class Transaction(BaseModel):
    merchant_name:    str   = Field(..., example="Amazon India")
    amount_inr:       float = Field(..., gt=0, example=1500.0)
    payment_mode:     str   = Field("UPI", example="UPI")
    transaction_type: str   = Field("debit", example="debit")

class PredictionResult(BaseModel):
    merchant_name:    str
    amount_inr:       float
    predicted_category: str
    co2_kg:           float
    co2_per_100_inr:  float
    emission_level:   str   # low / medium / high

class BatchRequest(BaseModel):
    transactions: List[Transaction]

class BatchResult(BaseModel):
    predictions:   List[PredictionResult]
    total_co2_kg:  float
    avg_co2_kg:    float


# ── helpers ────────────────────────────────────────────────────────
def _emission_level(co2: float) -> str:
    if co2 < 1.0:   return "low"
    if co2 < 10.0:  return "medium"
    return "high"

def _safe_encode(encoder, value: str, fallback: int = 0) -> int:
    try:
        return int(encoder.transform([value])[0])
    except Exception:
        return fallback

def _predict_one(txn: Transaction) -> PredictionResult:
    # 1. classify merchant
    pred_cat_enc = clf_pipeline.predict([txn.merchant_name])[0]
    pred_cat     = label_enc.inverse_transform([pred_cat_enc])[0]

    # 2. feature vector
    log_amount   = float(np.log1p(txn.amount_inr))
    cat_enc_val  = _safe_encode(cat_encoder, pred_cat)
    pm_enc_val   = _safe_encode(pm_encoder,  txn.payment_mode)
    tt_enc_val   = _safe_encode(tt_encoder,  txn.transaction_type)
    co2_factor   = CO2_FACTORS.get(pred_cat, 0.001)
    expected_co2 = txn.amount_inr * co2_factor

    X = np.array([[
        txn.amount_inr, log_amount, cat_enc_val,
        pm_enc_val, tt_enc_val, co2_factor, expected_co2,
    ]])

    co2_kg = float(max(0.0, co2_regressor.predict(X)[0]))

    return PredictionResult(
        merchant_name     = txn.merchant_name,
        amount_inr        = txn.amount_inr,
        predicted_category= pred_cat,
        co2_kg            = round(co2_kg, 4),
        co2_per_100_inr   = round(co2_kg / txn.amount_inr * 100, 4),
        emission_level    = _emission_level(co2_kg),
    )


# ── routes ─────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "carbon-footprint-v1"}


@app.get("/categories")
def get_categories():
    return {
        "categories": list(CO2_FACTORS.keys()),
        "co2_factors": CO2_FACTORS,
    }


@app.post("/predict", response_model=PredictionResult)
def predict(txn: Transaction):
    try:
        return _predict_one(txn)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResult)
def predict_batch(req: BatchRequest):
    if not req.transactions:
        raise HTTPException(status_code=400, detail="No transactions provided")
    if len(req.transactions) > 500:
        raise HTTPException(status_code=400, detail="Max batch size is 500")

    results = [_predict_one(t) for t in req.transactions]
    total   = sum(r.co2_kg for r in results)
    avg     = total / len(results)

    return BatchResult(
        predictions  = results,
        total_co2_kg = round(total, 4),
        avg_co2_kg   = round(avg, 4),
    )
