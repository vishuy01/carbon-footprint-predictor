"""
synthetic_data.py
Generates 10,000+ synthetic bank transactions with MCC codes,
merchant descriptions, amounts, and ground-truth CO2 emissions.
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# -------------------------------------------------------------------
# 1.  Category definitions
# -------------------------------------------------------------------
CATEGORIES = {
    "fuel_transport": {
        "merchants": ["Shell Petrol", "HP Fuel Station", "Indian Oil", "BPCL Pump",
                      "Reliance Petrol", "Essar Fuel", "Metro Cab", "Ola Ride",
                      "Uber India", "Rapido Bike"],
        "mcc_codes": ["5541", "5542", "4121", "4111"],
        "co2_per_inr": 0.0025,   # kg CO2 per INR spent
        "amount_range": (200, 3000),
    },
    "food_dining": {
        "merchants": ["Zomato Order", "Swiggy Delivery", "McDonald's", "KFC India",
                      "Domino's Pizza", "Burger King", "Haldiram's", "Barbeque Nation",
                      "Pizza Hut", "Subway India"],
        "mcc_codes": ["5812", "5814"],
        "co2_per_inr": 0.0015,
        "amount_range": (100, 2500),
    },
    "groceries": {
        "merchants": ["BigBasket", "Blinkit", "DMart", "Reliance Fresh",
                      "Spencer's Retail", "More Supermarket", "Zepto", "Nature's Basket",
                      "Godrej Nature's Basket", "Local Kirana Store"],
        "mcc_codes": ["5411", "5422"],
        "co2_per_inr": 0.0008,
        "amount_range": (200, 5000),
    },
    "utilities": {
        "merchants": ["TATA Power", "Adani Electricity", "BESCOM Bill", "MSEDCL Payment",
                      "Jio Recharge", "Airtel Bill", "BSES Rajdhani", "UP Power Corp",
                      "CESC Limited", "Torrent Power"],
        "mcc_codes": ["4911", "4813"],
        "co2_per_inr": 0.0020,
        "amount_range": (500, 8000),
    },
    "shopping_ecommerce": {
        "merchants": ["Amazon India", "Flipkart", "Myntra", "Ajio", "Nykaa",
                      "Meesho", "Snapdeal", "Tata CLiQ", "Croma", "Reliance Digital"],
        "mcc_codes": ["5945", "5961", "5311"],
        "co2_per_inr": 0.0012,
        "amount_range": (300, 15000),
    },
    "travel_flights": {
        "merchants": ["IndiGo Airlines", "Air India", "SpiceJet", "Vistara",
                      "GoFirst Airways", "AirAsia India", "IRCTC Booking",
                      "MakeMyTrip Flight", "Yatra Flight", "EaseMyTrip"],
        "mcc_codes": ["4511", "4722"],
        "co2_per_inr": 0.0045,
        "amount_range": (2000, 25000),
    },
    "healthcare": {
        "merchants": ["Apollo Pharmacy", "MedPlus", "Netmeds", "1mg Pharmacy",
                      "PharmEasy", "Apollo Hospital", "Fortis Healthcare",
                      "Max Hospital", "Practo Consult", "Lybrate"],
        "mcc_codes": ["5912", "8011", "8049"],
        "co2_per_inr": 0.0005,
        "amount_range": (100, 5000),
    },
    "entertainment": {
        "merchants": ["Netflix India", "Amazon Prime", "Hotstar Disney+", "Sony LIV",
                      "Spotify Premium", "BookMyShow", "PVR Cinemas", "INOX Movies",
                      "YouTube Premium", "Zee5 Subscription"],
        "mcc_codes": ["7832", "5735", "7922"],
        "co2_per_inr": 0.0003,
        "amount_range": (99, 3000),
    },
}

TRANSACTION_TYPES = ["debit", "credit"]
PAYMENT_MODES    = ["UPI", "Net Banking", "Credit Card", "Debit Card", "Wallet"]


# -------------------------------------------------------------------
# 2.  Generator
# -------------------------------------------------------------------
def generate_transactions(n: int = 10_000) -> pd.DataFrame:
    records = []
    start_date = datetime(2024, 1, 1)

    for i in range(n):
        category = random.choice(list(CATEGORIES.keys()))
        cfg      = CATEGORIES[category]

        merchant = random.choice(cfg["merchants"])
        mcc      = random.choice(cfg["mcc_codes"])
        amount   = round(random.uniform(*cfg["amount_range"]), 2)

        # Add realistic noise to CO2 factor (±20 %)
        noise      = random.uniform(0.80, 1.20)
        co2_kg     = round(amount * cfg["co2_per_inr"] * noise, 4)

        date = start_date + timedelta(
            days=random.randint(0, 364),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )

        records.append({
            "transaction_id":   f"TXN{100000 + i}",
            "date":             date.strftime("%Y-%m-%d"),
            "time":             date.strftime("%H:%M:%S"),
            "merchant_name":    merchant,
            "mcc_code":         mcc,
            "category":         category,
            "amount_inr":       amount,
            "transaction_type": random.choice(TRANSACTION_TYPES),
            "payment_mode":     random.choice(PAYMENT_MODES),
            "co2_kg":           co2_kg,
        })

    df = pd.DataFrame(records)
    return df


# -------------------------------------------------------------------
# 3.  Entry point
# -------------------------------------------------------------------
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    df = generate_transactions(10_000)

    out_path = os.path.join(out_dir, "transactions.csv")
    df.to_csv(out_path, index=False)

    print(f"✅  Generated {len(df):,} transactions → {out_path}")
    print(df.head())
    print("\nCategory distribution:")
    print(df["category"].value_counts())
    print(f"\nTotal CO2 (kg): {df['co2_kg'].sum():,.2f}")
    print(f"Avg CO2 per txn: {df['co2_kg'].mean():.4f} kg")
