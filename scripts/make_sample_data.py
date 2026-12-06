"""Generate the two demo datasets in ../sample_data (deterministic)."""
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent.parent / "sample_data"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(7)


def sprinkle_missing(df, col, frac):
    idx = rng.choice(df.index, int(frac * len(df)), replace=False)
    df.loc[idx, col] = np.nan


# ---------------------------------------------------------------- customers (classification)
n = 600
age = rng.integers(18, 66, n).astype(float)
salary = np.round(rng.lognormal(10.7, 0.45, n), -2)
gender = rng.choice(["Male", "Female"], n)
region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
membership = rng.choice(["Basic", "Silver", "Gold"], n, p=[0.5, 0.35, 0.15])
visits = rng.poisson(4, n)
past = rng.poisson(2, n)
z = 1.8 * (-3.6 + 0.00004 * np.minimum(salary, 150_000) + 0.28 * visits + 0.22 * past + 0.012 * (age - 40)
           + np.select([membership == "Silver", membership == "Gold"], [0.4, 0.9], 0))
purchase = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
cust = pd.DataFrame({
    "CustomerID": [f"C{1000 + i}" for i in range(n)], "Age": age, "Salary": salary, "Gender": gender,
    "Region": region, "Membership": membership, "VisitsPerMonth": visits, "PastPurchases": past,
    "Purchase": purchase,
})
sprinkle_missing(cust, "Age", 0.05)
sprinkle_missing(cust, "Salary", 0.04)
sprinkle_missing(cust, "Region", 0.03)
cust.loc[[3, 40, 77], "Salary"] = [1_900_000, 2_400_000, 1_650_000]  # outliers
dups = cust.sample(8, random_state=1)
cust = pd.concat([cust, dups], ignore_index=True)
cust.to_csv(out / "customer_purchase.csv", index=False)

# ---------------------------------------------------------------- store sales (regression)
n = 500
ad = np.round(rng.uniform(500, 12000, n), 0)
price = np.round(rng.uniform(5, 40, n), 2)
size = rng.integers(800, 6000, n).astype(float)
season = rng.choice(["Winter", "Spring", "Summer", "Autumn"], n)
promo = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
comp = rng.integers(0, 8, n)
sales = (2000 + 0.9 * ad - 55 * price + 1.4 * size - 160 * comp
         + np.select([season == "Summer", season == "Winter"], [1800, -900], 0)
         + np.where(promo == "Yes", 2200, 0) + rng.normal(0, 900, n))
sales_df = pd.DataFrame({"AdSpend": ad, "Price": price, "StoreSize": size, "Season": season,
                         "Promotion": promo, "Competitors": comp, "WeeklySales": np.round(sales, 2)})
sprinkle_missing(sales_df, "AdSpend", 0.03)
sprinkle_missing(sales_df, "Season", 0.02)
sales_df.to_csv(out / "sales_forecast.csv", index=False)
print("wrote", [p.name for p in out.glob("*.csv")])
