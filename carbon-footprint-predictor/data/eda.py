"""
eda.py
Exploratory Data Analysis for Carbon Footprint Predictor.
Generates plots saved to /data/plots/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── paths ──────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "transactions.csv")
PLOT_DIR  = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


# ── load ───────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
print(f"Dataset shape : {df.shape}")
print(df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nBasic stats:\n", df[["amount_inr", "co2_kg"]].describe())


# ── 1. CO2 distribution ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["co2_kg"], bins=50, kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("CO₂ Emission Distribution (kg)")
axes[0].set_xlabel("CO₂ (kg)")

sns.histplot(np.log1p(df["co2_kg"]), bins=50, kde=True, ax=axes[1], color="#DD8452")
axes[1].set_title("Log-transformed CO₂ Distribution")
axes[1].set_xlabel("log(1 + CO₂)")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_co2_distribution.png"))
plt.close()
print("✅ Plot 1 saved")


# ── 2. CO2 by category ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
cat_stats = (
    df.groupby("category")["co2_kg"]
    .agg(["mean", "median", "sum"])
    .sort_values("mean", ascending=False)
)
cat_stats["mean"].plot(kind="bar", ax=ax, color=sns.color_palette("muted", len(cat_stats)))
ax.set_title("Average CO₂ Emission by Category")
ax.set_xlabel("Category")
ax.set_ylabel("Avg CO₂ (kg)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_co2_by_category.png"))
plt.close()
print("✅ Plot 2 saved")


# ── 3. Amount vs CO2 scatter ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sample = df.sample(2000, random_state=42)
palette = sns.color_palette("tab10", n_colors=df["category"].nunique())
cat_order = df["category"].unique()
color_map = {cat: palette[i] for i, cat in enumerate(cat_order)}

for cat, grp in sample.groupby("category"):
    ax.scatter(grp["amount_inr"], grp["co2_kg"],
               alpha=0.4, s=15, label=cat, color=color_map[cat])

ax.set_title("Transaction Amount vs CO₂ Emission")
ax.set_xlabel("Amount (INR)")
ax.set_ylabel("CO₂ (kg)")
ax.legend(loc="upper left", fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_amount_vs_co2.png"))
plt.close()
print("✅ Plot 3 saved")


# ── 4. Monthly CO2 trend ──────────────────────────────────────────
df["month"] = df["date"].dt.to_period("M")
monthly = df.groupby("month")["co2_kg"].sum().reset_index()
monthly["month_str"] = monthly["month"].astype(str)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly["month_str"], monthly["co2_kg"], marker="o", linewidth=2, color="#4C72B0")
ax.fill_between(monthly["month_str"], monthly["co2_kg"], alpha=0.15, color="#4C72B0")
ax.set_title("Monthly Total CO₂ Emissions")
ax.set_xlabel("Month")
ax.set_ylabel("Total CO₂ (kg)")
ax.set_xticklabels(monthly["month_str"], rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_monthly_co2_trend.png"))
plt.close()
print("✅ Plot 4 saved")


# ── 5. Heatmap: category × payment mode ──────────────────────────
pivot = df.pivot_table(values="co2_kg", index="category",
                       columns="payment_mode", aggfunc="mean")
fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, linewidths=0.5)
ax.set_title("Avg CO₂ (kg) — Category × Payment Mode")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_heatmap_category_payment.png"))
plt.close()
print("✅ Plot 5 saved")


# ── 6. Correlation matrix ─────────────────────────────────────────
num_cols = ["amount_inr", "co2_kg"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", ax=ax,
            vmin=-1, vmax=1, linewidths=0.5)
ax.set_title("Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_correlation_matrix.png"))
plt.close()
print("✅ Plot 6 saved")

print(f"\n✅  All EDA plots saved to → {PLOT_DIR}")
