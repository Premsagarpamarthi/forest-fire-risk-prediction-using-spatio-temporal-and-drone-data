import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed_with_future_label.csv"
PRED = ROOT / "data" / "final_risk_predictions.csv"

print("Loading datasets...")

df_true = pd.read_csv(DATA, usecols=["lat", "lon", "date", "future_label"], parse_dates=["date"])
df_pred = pd.read_csv(PRED, parse_dates=["date"])

print("Merging on lat, lon, date...")
df = df_true.merge(df_pred, on=["lat", "lon", "date"], how="inner")

print("Merged rows:", len(df))

fire = df[df["future_label"] == 1]["risk_prob"]
nonfire = df[df["future_label"] == 0]["risk_prob"]

plt.figure()
plt.hist(nonfire, bins=30, alpha=0.5, label="No Fire")
plt.hist(fire, bins=30, alpha=0.5, label="Fire")
plt.legend()
plt.title("Risk Probability: Fire vs Non-Fire")
plt.xlabel("Predicted Probability")
plt.ylabel("Frequency")
plt.savefig(ROOT / "models" / "fire_vs_nonfire.png")
plt.close()

print("Saved: fire_vs_nonfire.png")