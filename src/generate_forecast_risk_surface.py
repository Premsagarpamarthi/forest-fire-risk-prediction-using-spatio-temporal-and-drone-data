import numpy as np
import pandas as pd
import joblib
import folium
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "rf_quick.pkl"
OUT = ROOT / "maps" / "forecast_risk_surface.html"

print("Loading model...")
model = joblib.load(MODEL)

# -------------------------
# 1. Create Spatial Grid
# -------------------------
lat_range = np.arange(-60, 75, 1.0)
lon_range = np.arange(-180, 180, 1.0)

grid = pd.DataFrame(
    [(lat, lon) for lat in lat_range for lon in lon_range],
    columns=["lat", "lon"]
)

# -------------------------
# 2. Assign Forecast Date
# -------------------------
forecast_date = datetime(2026, 3, 1)

grid["date"] = forecast_date
grid["month"] = forecast_date.month
grid["season"] = "summer"  # adjust based on month logic
grid["is_day"] = 1

# Create grid_id same way as training
grid["lat_bin"] = (grid["lat"] / 0.5).round() * 0.5
grid["lon_bin"] = (grid["lon"] / 0.5).round() * 0.5
grid["grid_id"] = grid["lat_bin"].astype(str) + "_" + grid["lon_bin"].astype(str)

# -------------------------
# 3. Prepare Features
# -------------------------
X = grid[["season", "is_day", "grid_id"]]
X = pd.get_dummies(X).fillna(0)
X = X.reindex(columns=model.feature_names_in_, fill_value=0)

print("Predicting risk surface...")
grid["risk_prob"] = model.predict_proba(X)[:, 1]

# -------------------------
# 4. Create Heat Map
# -------------------------
m = folium.Map(location=[20, 78], zoom_start=2)

for _, row in grid.iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=3,
        color="red" if row["risk_prob"] > 0.66 else
              "orange" if row["risk_prob"] > 0.33 else
              "green",
        fill=True,
        fill_opacity=0.5
    ).add_to(m)

m.save(OUT)
print("Forecast surface saved:", OUT)