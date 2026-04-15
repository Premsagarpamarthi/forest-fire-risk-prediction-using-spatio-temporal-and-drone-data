import pandas as pd
from pathlib import Path
import folium
import joblib
import numpy as np

print("GRID RISK MAP SCRIPT STARTED")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_with_future_label.csv"
MODEL = ROOT / "models" / "rf_quick.pkl"
MAPS = ROOT / "maps"
MAPS.mkdir(exist_ok=True)

OUT_MAP = MAPS / "grid_risk_map.html"

print("Loading model...")
model = joblib.load(MODEL)

print("Loading data...")
df = pd.read_csv(DATA)

# Sample to avoid overload
df = df.sample(100000, random_state=42).reset_index(drop=True)

# Drop leakage columns
drop_cols = [
    "future_label",
    "frp",
    "brightness",
    "frp_high",
    "bright_high",
    "date"
]

X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

# One-hot encode categorical columns
obj_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
if obj_cols:
    X = pd.get_dummies(X, columns=obj_cols, drop_first=True)

X = X.fillna(0)

# Align features to model
X = X.reindex(columns=model.feature_names_in_, fill_value=0)

print("Predicting risk...")
df["risk_prob"] = model.predict_proba(X)[:, 1]

# ---------------- GRID AGGREGATION ---------------- #

print("Aggregating by grid_id...")

grid_df = (
    df.groupby("grid_id")
      .agg({
          "lat": "mean",
          "lon": "mean",
          "risk_prob": "mean"
      })
      .reset_index()
)

# ---------------- MAP ---------------- #

m = folium.Map(location=[20, 78], zoom_start=4, tiles="OpenStreetMap")

print("Adding clean dots...")

def risk_style(p):
    if p >= 0.66:
        return {"color": "#cc0000", "radius": 5, "opacity": 0.9}
    elif p >= 0.33:
        return {"color": "#ff9900", "radius": 4, "opacity": 0.8}
    else:
        return {"color": "#2ecc71", "radius": 3, "opacity": 0.7}

for _, row in df.iterrows():
    style = risk_style(row["risk_prob"])

    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=style["radius"],
        color=style["color"],
        fill=True,
        fill_opacity=style["opacity"],
        popup=f"Risk: {row['risk_prob']:.2f}"
    ).add_to(m)


m.save(OUT_MAP)
print("GRID MAP GENERATED:", OUT_MAP)
