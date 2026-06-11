# 🌿 Carbon Footprint Predictor from Bank Transactions

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?logo=streamlit)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://docker.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikit-learn)](https://scikit-learn.org)

> Predict CO₂ emissions from bank transactions using **NLP + Machine Learning**.  
> Maps merchant names to emission categories via TF-IDF classification, then estimates CO₂ in kg using a Random Forest regressor — achieving **R² = 0.98** on hold-out data.

---

## 📋 Project Overview

Banks and Fintech apps are increasingly offering carbon footprint tracking as a feature (e.g., Aspiration, Bunq, Klarna). This project builds the ML backend for such a feature:

1. **NLP Classifier** — TF-IDF + Logistic Regression classifies merchant names into 8 emission categories (100% accuracy on test set)
2. **CO2 Regressor** — Random Forest predicts CO₂ in kg per transaction (R² = 0.98)
3. **FastAPI REST API** — Single + batch prediction endpoints
4. **Streamlit Dashboard** — Interactive UI with trend charts and live prediction
5. **Docker** — Fully containerized, one-command deployment

---

## 🗂️ Project Structure

```
carbon-footprint-predictor/
├── data/
│   ├── synthetic_data.py      # Generates 10,000 labelled transactions
│   ├── eda.py                 # EDA + 6 saved plots
│   ├── nlp_pipeline.py        # Trains + saves all models
│   ├── transactions.csv       # Generated dataset (auto-created)
│   └── plots/                 # EDA visualizations
├── models/                    # Saved model artifacts (auto-created)
│   ├── clf_pipeline.pkl
│   ├── co2_regressor.pkl
│   ├── label_encoder.pkl
│   ├── cat_encoder.pkl
│   ├── pm_encoder.pkl
│   ├── tt_encoder.pkl
│   └── co2_factors.json
├── app/
│   ├── fastapi_app.py         # REST API
│   └── streamlit_app.py       # Interactive dashboard
├── Dockerfile
├── docker-entrypoint.sh
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Option 1 — Local Setup

```bash
# 1. Clone and install
git clone https://github.com/vishuy01/carbon-footprint-predictor.git
cd carbon-footprint-predictor
pip install -r requirements.txt

# 2. Generate data
python data/synthetic_data.py

# 3. Train models
python data/nlp_pipeline.py

# 4. Run EDA (optional)
python data/eda.py

# 5. Start FastAPI
uvicorn app.fastapi_app:app --reload --port 8000

# 6. Start Streamlit (new terminal)
streamlit run app/streamlit_app.py
```

### Option 2 — Docker

```bash
docker build -t carbon-predictor .
docker run -p 8000:8000 -p 8501:8501 carbon-predictor
```

---

## 🔌 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Single Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "merchant_name": "IndiGo Airlines",
    "amount_inr": 5000,
    "payment_mode": "Credit Card",
    "transaction_type": "debit"
  }'
```

**Response:**
```json
{
  "merchant_name": "IndiGo Airlines",
  "amount_inr": 5000.0,
  "predicted_category": "travel_flights",
  "co2_kg": 22.4830,
  "co2_per_100_inr": 0.4497,
  "emission_level": "high"
}
```

### Batch Prediction
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"merchant_name": "Zomato Order", "amount_inr": 350, "payment_mode": "UPI", "transaction_type": "debit"},
      {"merchant_name": "TATA Power",   "amount_inr": 2200, "payment_mode": "Net Banking", "transaction_type": "debit"}
    ]
  }'
```

Interactive API docs: **http://localhost:8000/docs**

---

## 📊 Model Performance

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Random Forest (final) | **0.9828** | 2.80 | 1.05 |
| Gradient Boosting | 0.9806 | 2.98 | 1.08 |

| NLP Classifier | Accuracy |
|---|---|
| TF-IDF + Logistic Regression | **100%** (8 categories) |
| 5-Fold CV | 1.000 ± 0.000 |

---

## 🏷️ Emission Categories

| Category | CO₂ Factor (kg/INR) | Example Merchants |
|---|---|---|
| travel_flights | 0.0045 | IndiGo, Air India, IRCTC |
| fuel_transport | 0.0025 | Shell, BPCL, Ola, Uber |
| utilities | 0.0020 | TATA Power, Jio, Airtel |
| food_dining | 0.0015 | Zomato, Swiggy, McDonald's |
| shopping_ecommerce | 0.0012 | Amazon, Flipkart, Myntra |
| groceries | 0.0008 | BigBasket, DMart, Blinkit |
| healthcare | 0.0005 | Apollo, PharmEasy, 1mg |
| entertainment | 0.0003 | Netflix, Hotstar, Spotify |

---

## 🛠️ Tech Stack

- **Python 3.11** — Core language
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — TF-IDF, Logistic Regression, Random Forest
- **Plotly / Seaborn / Matplotlib** — Visualizations
- **FastAPI** — REST API with auto-docs
- **Streamlit** — Interactive dashboard
- **Docker** — Containerization

---

## 👤 Author

**Vishal Kumar Mishra**  
B.Tech Computer Science (AI & Data Science) — Uttarakhand Technical University  
[LinkedIn](https://linkedin.com/in/vishuy) · [GitHub](https://github.com/vishuy01)
