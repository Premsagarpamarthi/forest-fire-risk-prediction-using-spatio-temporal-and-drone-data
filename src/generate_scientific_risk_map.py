import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

print("SCIENTIFIC RISK MAP GENERATION")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_with_future_label.csv"
MODEL = ROOT / "models" / "rf_quick.pkl"
OUT = ROOT / "maps" / "scientific_risk_map.png"

# Load data
df = pd.read_csv(DATA)
df = df.sample(300000, random_state=42)

# Prepare features
drop_cols = ["future_label","frp","brightness","frp_high","bright_high","date"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

obj_cols = X.select_dtypes(include=["object"]).columns.tolist()
if obj_cols:
    X = pd.get_dummies(X, columns=obj_cols, drop_first=True)

X = X.fillna(0)

# Load model
model = joblib.load(MODEL)
X = X.reindex(columns=model.feature_names_in_, fill_value=0)

df["risk_prob"] = model.predict_proba(X)[:,1]

# Spatial aggregation
grid = df.groupby(["lat_bin","lon_bin"])["risk_prob"].mean().reset_index()

# Create 2D pivot
pivot = grid.pivot(index="lat_bin", columns="lon_bin", values="risk_prob")

plt.figure(figsize=(12,8))
im = plt.imshow(
    pivot,
    cmap="RdYlGn_r",   # green to red
    origin="lower"
)

plt.colorbar(im, label="Fire Risk Probability")
plt.title("Forest Fire Risk Mapping (Scientific Surface)")
plt.xlabel("Longitude Grid")
plt.ylabel("Latitude Grid")

plt.tight_layout()
plt.savefig(OUT, dpi=300)

print("Scientific Risk Map saved at:", OUT)