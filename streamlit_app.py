
import os, json, pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Carbon Footprint Predictor", page_icon="🌿", layout="wide")

@st.cache_resource
def load_models():
    def _l(n):
        with open(f"models/{n}","rb") as f: return pickle.load(f)
    clf  = _l("clf_pipeline.pkl")
    reg  = _l("co2_regressor.pkl")
    le   = _l("label_encoder.pkl")
    cat_e= _l("cat_encoder.pkl")
    pm_e = _l("pm_encoder.pkl")
    tt_e = _l("tt_encoder.pkl")
    with open("models/co2_factors.json") as f: factors = json.load(f)
    with open("models/features.json")   as f: feats   = json.load(f)
    return clf, reg, le, cat_e, pm_e, tt_e, factors, feats

clf, reg, le, cat_e, pm_e, tt_e, CO2_FACTORS, FEATURES = load_models()
df = pd.read_csv("transactions.csv", parse_dates=["date"])

def predict_co2(merchant, amount, pm, tt):
    cat_enc = clf.predict([merchant])[0]
    cat     = le.inverse_transform([cat_enc])[0]
    def safe(enc, v):
        try: return int(enc.transform([v])[0])
        except: return 0
    factor  = CO2_FACTORS.get(cat, 0.001)
    log_amt = float(np.log1p(amount))
    X = pd.DataFrame([[amount, log_amt, safe(cat_e,cat), safe(pm_e,pm),
                       safe(tt_e,tt), factor, amount*factor]], columns=FEATURES)
    co2 = float(max(0, reg.predict(X)[0]))
    return cat, round(co2, 4)

st.title("🌿 Carbon Footprint Predictor")
st.caption("Predict CO₂ emissions from bank transactions using NLP + ML")

# Sidebar
st.sidebar.header("⚙️ Predict a Transaction")
merchant = st.sidebar.text_input("Merchant Name", "Amazon India")
amount   = st.sidebar.number_input("Amount (INR)", 1.0, 100000.0, 1500.0, 100.0)
pm       = st.sidebar.selectbox("Payment Mode", ["UPI","Net Banking","Credit Card","Debit Card","Wallet"])
tt       = st.sidebar.selectbox("Transaction Type", ["debit","credit"])

if st.sidebar.button("🔍 Predict CO₂", use_container_width=True):
    cat, co2 = predict_co2(merchant, amount, pm, tt)
    level = "🟢 Low" if co2 < 1 else ("🟡 Medium" if co2 < 10 else "🔴 High")
    st.sidebar.success(f"**Category:** {cat.replace(chr(95),' ').title()}")
    st.sidebar.metric("CO₂ Emission", f"{co2:.4f} kg")
    st.sidebar.metric("Emission Level", level)

# Main dashboard
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Transactions", f"{len(df):,}")
c2.metric("Total CO₂ (kg)",     f"{df['co2_kg'].sum():,.1f}")
c3.metric("Avg CO₂ / Txn",     f"{df['co2_kg'].mean():.2f} kg")
c4.metric("Avg Amount",         f"₹{df['amount_inr'].mean():,.0f}")

col1, col2 = st.columns(2)
with col1:
    cat_mean = df.groupby("category")["co2_kg"].mean().sort_values(ascending=True)
    fig = px.bar(cat_mean, orientation="h", title="Avg CO₂ by Category",
                 color=cat_mean.values, color_continuous_scale="YlOrRd")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    cat_stats = df.groupby("category")["co2_kg"].sum().reset_index()
    fig2 = px.pie(cat_stats, values="co2_kg", names="category",
                  title="CO₂ Share by Category",
                  color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig2, use_container_width=True)

df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
monthly = df.groupby("month")["co2_kg"].sum().reset_index()
fig3 = px.line(monthly, x="month", y="co2_kg", markers=True,
               title="Monthly Total CO₂ Trend", color_discrete_sequence=["#2ecc71"])
st.plotly_chart(fig3, use_container_width=True)

st.subheader("📋 Sample Data")
st.dataframe(df.head(100), use_container_width=True)
