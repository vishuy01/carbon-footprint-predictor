"""
streamlit_app.py
Interactive Carbon Footprint Predictor Dashboard.

Run with:
  streamlit run app/streamlit_app.py
"""

import os, sys, json, pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── resolve model paths ────────────────────────────────────────────
APP_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.dirname(APP_DIR)
MODEL_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR  = os.path.join(ROOT_DIR, "data")

@st.cache_resource
def load_models():
    def _load(name):
        with open(os.path.join(MODEL_DIR, name), "rb") as f:
            return pickle.load(f)
    clf    = _load("clf_pipeline.pkl")
    reg    = _load("co2_regressor.pkl")
    le     = _load("label_encoder.pkl")
    cat_e  = _load("cat_encoder.pkl")
    pm_e   = _load("pm_encoder.pkl")
    tt_e   = _load("tt_encoder.pkl")
    with open(os.path.join(MODEL_DIR, "co2_factors.json")) as f:
        factors = json.load(f)
    return clf, reg, le, cat_e, pm_e, tt_e, factors

clf, reg, le, cat_e, pm_e, tt_e, CO2_FACTORS = load_models()

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(DATA_DIR, "transactions.csv"),
                       parse_dates=["date"])

df = load_data()

# ── prediction helper ──────────────────────────────────────────────
def predict_co2(merchant, amount, payment_mode, txn_type):
    pred_cat_enc = clf.predict([merchant])[0]
    pred_cat     = le.inverse_transform([pred_cat_enc])[0]

    def safe_enc(enc, val):
        try: return int(enc.transform([val])[0])
        except: return 0

    log_amount   = float(np.log1p(amount))
    cat_enc_val  = safe_enc(cat_e, pred_cat)
    pm_enc_val   = safe_enc(pm_e,  payment_mode)
    tt_enc_val   = safe_enc(tt_e,  txn_type)
    co2_factor   = CO2_FACTORS.get(pred_cat, 0.001)
    expected_co2 = amount * co2_factor

    X = np.array([[amount, log_amount, cat_enc_val,
                   pm_enc_val, tt_enc_val, co2_factor, expected_co2]])
    co2_kg = float(max(0.0, reg.predict(X)[0]))
    return pred_cat, round(co2_kg, 4)

# ── page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Carbon Footprint Predictor",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 Carbon Footprint Predictor")
st.caption("Predict CO₂ emissions from bank transactions using NLP + Machine Learning")

# ── sidebar ────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Predict a Transaction")

merchant     = st.sidebar.text_input("Merchant Name", value="Amazon India")
amount       = st.sidebar.number_input("Amount (INR)", min_value=1.0,
                                        max_value=100000.0, value=1500.0, step=100.0)
payment_mode = st.sidebar.selectbox("Payment Mode",
    ["UPI", "Net Banking", "Credit Card", "Debit Card", "Wallet"])
txn_type     = st.sidebar.selectbox("Transaction Type", ["debit", "credit"])

if st.sidebar.button("🔍 Predict CO₂", use_container_width=True):
    cat, co2 = predict_co2(merchant, amount, payment_mode, txn_type)
    level = "🟢 Low" if co2 < 1 else ("🟡 Medium" if co2 < 10 else "🔴 High")

    st.sidebar.success(f"**Category:** {cat.replace('_', ' ').title()}")
    st.sidebar.metric("CO₂ Emission", f"{co2:.4f} kg", help="Predicted CO₂ in kg")
    st.sidebar.metric("Emission Level", level)
    st.sidebar.metric("CO₂ per ₹100", f"{co2/amount*100:.4f} kg")

# ── tabs ───────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", "📈 Trends", "🏷️ Categories", "📋 Raw Data"
])

# ────── Tab 1 : Overview ──────────────────────────────────────────
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(df):,}")
    c2.metric("Total CO₂ (kg)",     f"{df['co2_kg'].sum():,.1f}")
    c3.metric("Avg CO₂ / Txn (kg)", f"{df['co2_kg'].mean():.2f}")
    c4.metric("Avg Amount (INR)",   f"₹{df['amount_inr'].mean():,.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(df, x="co2_kg", nbins=60,
                           title="CO₂ Emission Distribution",
                           color_discrete_sequence=["#4C72B0"],
                           labels={"co2_kg": "CO₂ (kg)"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cat_mean = df.groupby("category")["co2_kg"].mean().sort_values(ascending=True)
        fig2 = px.bar(cat_mean, orientation="h",
                      title="Avg CO₂ by Category",
                      labels={"value": "Avg CO₂ (kg)", "index": ""},
                      color=cat_mean.values,
                      color_continuous_scale="YlOrRd")
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

# ────── Tab 2 : Trends ───────────────────────────────────────────
with tab2:
    df["month"] = df["date"].dt.to_period("M").astype(str)
    monthly = df.groupby("month").agg(
        total_co2=("co2_kg", "sum"),
        txn_count=("transaction_id", "count"),
    ).reset_index()

    fig3 = px.line(monthly, x="month", y="total_co2",
                   title="Monthly Total CO₂ Emissions",
                   markers=True,
                   labels={"total_co2": "CO₂ (kg)", "month": "Month"},
                   color_discrete_sequence=["#2ecc71"])
    fig3.update_xaxes(tickangle=45)
    st.plotly_chart(fig3, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig4 = px.scatter(df.sample(2000, random_state=1),
                          x="amount_inr", y="co2_kg", color="category",
                          title="Amount vs CO₂ (2,000 sample)",
                          labels={"amount_inr": "Amount (INR)", "co2_kg": "CO₂ (kg)"},
                          opacity=0.5)
        st.plotly_chart(fig4, use_container_width=True)

    with col2:
        pm_co2 = df.groupby("payment_mode")["co2_kg"].mean().sort_values(ascending=False)
        fig5   = px.bar(pm_co2, title="Avg CO₂ by Payment Mode",
                        labels={"value": "Avg CO₂ (kg)", "index": ""},
                        color=pm_co2.values,
                        color_continuous_scale="Blues")
        fig5.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig5, use_container_width=True)

# ────── Tab 3 : Categories ───────────────────────────────────────
with tab3:
    cat_stats = df.groupby("category").agg(
        total_co2=("co2_kg", "sum"),
        avg_co2=("co2_kg", "mean"),
        txn_count=("transaction_id", "count"),
        total_spend=("amount_inr", "sum"),
    ).reset_index().sort_values("total_co2", ascending=False)

    fig6 = px.pie(cat_stats, values="total_co2", names="category",
                  title="CO₂ Share by Category",
                  color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig6, use_container_width=True)

    st.dataframe(
        cat_stats.style.format({
            "total_co2":  "{:.2f}",
            "avg_co2":    "{:.4f}",
            "total_spend":"{:.2f}",
        }),
        use_container_width=True,
    )

# ────── Tab 4 : Raw Data ─────────────────────────────────────────
with tab4:
    st.dataframe(df.head(200), use_container_width=True)
    st.download_button(
        "⬇️ Download Full Dataset (CSV)",
        data=df.to_csv(index=False),
        file_name="transactions.csv",
        mime="text/csv",
    )
