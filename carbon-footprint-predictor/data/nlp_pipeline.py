"""
nlp_pipeline.py
NLP-based merchant classifier + CO2 regression pipeline.

Steps:
  1. TF-IDF on merchant_name  →  classify into 8 emission categories
  2. Feature engineering       →  train Random Forest regressor for CO2 prediction
  3. Save models to /models/
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, accuracy_score,
    mean_squared_error, r2_score, mean_absolute_error,
)
import warnings
warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "transactions.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── load data ──────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} transactions")


# ==================================================================
# PART 1 — NLP Classifier (Merchant → Category)
# ==================================================================
print("\n" + "="*55)
print("PART 1 : NLP Category Classifier")
print("="*55)

X_text = df["merchant_name"]
y_cat  = df["category"]

le = LabelEncoder()
y_enc = le.fit_transform(y_cat)

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X_text, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

clf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        C=5.0,
        solver="lbfgs",
    )),
])

clf_pipeline.fit(X_train_t, y_train_t)
y_pred_t = clf_pipeline.predict(X_test_t)

acc = accuracy_score(y_test_t, y_pred_t)
print(f"\nTest Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test_t, y_pred_t,
                             target_names=le.classes_))

# 5-fold CV
cv_scores = cross_val_score(clf_pipeline, X_text, y_enc, cv=5, scoring="accuracy")
print(f"5-Fold CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# save
pickle.dump(clf_pipeline, open(os.path.join(MODEL_DIR, "clf_pipeline.pkl"), "wb"))
pickle.dump(le,           open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb"))
print("\n✅  Classifier saved")


# ==================================================================
# PART 2 — CO2 Regression
# ==================================================================
print("\n" + "="*55)
print("PART 2 : CO2 Emission Regressor")
print("="*55)

# Feature engineering
df["predicted_category"] = le.inverse_transform(clf_pipeline.predict(df["merchant_name"]))

# CO2 factor per category
co2_factors = {
    "fuel_transport":     0.0025,
    "food_dining":        0.0015,
    "groceries":          0.0008,
    "utilities":          0.0020,
    "shopping_ecommerce": 0.0012,
    "travel_flights":     0.0045,
    "healthcare":         0.0005,
    "entertainment":      0.0003,
}

cat_enc     = LabelEncoder()
pm_enc      = LabelEncoder()
tt_enc      = LabelEncoder()

df["cat_encoded"] = cat_enc.fit_transform(df["category"])
df["pm_encoded"]  = pm_enc.fit_transform(df["payment_mode"])
df["tt_encoded"]  = tt_enc.fit_transform(df["transaction_type"])
df["co2_factor"]  = df["category"].map(co2_factors)
df["expected_co2"]= df["amount_inr"] * df["co2_factor"]
df["log_amount"]  = np.log1p(df["amount_inr"])

FEATURES = [
    "amount_inr", "log_amount", "cat_encoded",
    "pm_encoded", "tt_encoded", "co2_factor", "expected_co2",
]

X = df[FEATURES]
y = df["co2_kg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Random Forest ---
rf = RandomForestRegressor(n_estimators=200, max_depth=12,
                           min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

mse_rf  = mean_squared_error(y_test, y_pred_rf)
r2_rf   = r2_score(y_test, y_pred_rf)
mae_rf  = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)

print(f"\n[Random Forest]")
print(f"  R²   : {r2_rf:.4f}")
print(f"  RMSE : {rmse_rf:.4f}")
print(f"  MAE  : {mae_rf:.4f}")

# --- Gradient Boosting ---
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                max_depth=5, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)

r2_gb   = r2_score(y_test, y_pred_gb)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
mae_gb  = mean_absolute_error(y_test, y_pred_gb)

print(f"\n[Gradient Boosting]")
print(f"  R²   : {r2_gb:.4f}")
print(f"  RMSE : {rmse_gb:.4f}")
print(f"  MAE  : {mae_gb:.4f}")

# pick best
best_model = rf if r2_rf >= r2_gb else gb
best_name  = "RandomForest" if r2_rf >= r2_gb else "GradientBoosting"
print(f"\n✅  Best model : {best_name}")

# feature importance
feat_imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature Importances:")
print(feat_imp)

# save
pickle.dump(best_model, open(os.path.join(MODEL_DIR, "co2_regressor.pkl"), "wb"))
pickle.dump(cat_enc,    open(os.path.join(MODEL_DIR, "cat_encoder.pkl"), "wb"))
pickle.dump(pm_enc,     open(os.path.join(MODEL_DIR, "pm_encoder.pkl"), "wb"))
pickle.dump(tt_enc,     open(os.path.join(MODEL_DIR, "tt_encoder.pkl"), "wb"))

# save feature list & CO2 factors for inference
import json
json.dump(FEATURES,    open(os.path.join(MODEL_DIR, "features.json"), "w"))
json.dump(co2_factors, open(os.path.join(MODEL_DIR, "co2_factors.json"), "w"))

print(f"\n✅  All models saved to → {MODEL_DIR}")
print("\nDone.")
