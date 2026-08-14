
import os, json, pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List

def _load(name):
    with open(f"models/{name}", "rb") as f: return pickle.load(f)

clf_pipeline = _load("clf_pipeline.pkl")
co2_regressor= _load("co2_regressor.pkl")
cat_encoder  = _load("cat_encoder.pkl")
pm_encoder   = _load("pm_encoder.pkl")
tt_encoder   = _load("tt_encoder.pkl")
label_enc    = _load("label_encoder.pkl")
with open("models/co2_factors.json") as f: CO2_FACTORS = json.load(f)
with open("models/features.json")   as f: FEATURES    = json.load(f)

app = FastAPI(title="Carbon Footprint Predictor API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Transaction(BaseModel):
    merchant_name:    str   = Field(..., example="Amazon India")
    amount_inr:       float = Field(..., gt=0, example=1500.0)
    payment_mode:     str   = Field("UPI")
    transaction_type: str   = Field("debit")

def safe_enc(enc, val):
    try: return int(enc.transform([val])[0])
    except: return 0

def _predict_one(txn):
    cat_enc_val = clf_pipeline.predict([txn.merchant_name])[0]
    pred_cat    = label_enc.inverse_transform([cat_enc_val])[0]
    log_amt     = float(np.log1p(txn.amount_inr))
    factor      = CO2_FACTORS.get(pred_cat, 0.001)
    exp_co2     = txn.amount_inr * factor
    X = pd.DataFrame([[txn.amount_inr, log_amt,
                       safe_enc(cat_encoder, pred_cat),
                       safe_enc(pm_encoder, txn.payment_mode),
                       safe_enc(tt_encoder, txn.transaction_type),
                       factor, exp_co2]], columns=FEATURES)
    co2 = float(max(0, co2_regressor.predict(X)[0]))
    level = "low" if co2 < 1 else ("medium" if co2 < 10 else "high")
    return {"merchant_name": txn.merchant_name, "amount_inr": txn.amount_inr,
            "predicted_category": pred_cat, "co2_kg": round(co2,4),
            "co2_per_100_inr": round(co2/txn.amount_inr*100,4),
            "emission_level": level}

@app.get("/health")
def health(): return {"status": "ok"}

@app.get("/categories")
def categories(): return {"categories": list(CO2_FACTORS.keys()), "co2_factors": CO2_FACTORS}

@app.post("/predict")
def predict(txn: Transaction):
    try: return _predict_one(txn)
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

class BatchRequest(BaseModel):
    transactions: List[Transaction]

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    results = [_predict_one(t) for t in req.transactions]
    total   = sum(r["co2_kg"] for r in results)
    return {"predictions": results, "total_co2_kg": round(total,4), "avg_co2_kg": round(total/len(results),4)}
