import pandas as pd
import folium
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "test_risk_predictions.csv"
OUT = ROOT / "maps" / "grid_risk_map.html"

print("Loading test predictions...")
df = pd.read_csv(DATA)

# Create spatial bins (same as training)
df["lat_bin"] = (df["lat"] / 0.5).round() * 0.5
df["lon_bin"] = (df["lon"] / 0.5).round() * 0.5

# Aggregate average risk per grid
grid = df.groupby(["lat_bin", "lon_bin"])["risk_prob"].mean().reset_index()

print("Generating grid map...")

m = folium.Map(location=[20, 78], zoom_start=4)

def risk_color(p):
    if p >= 0.66:
        return "red"
    elif p >= 0.33:
        return "orange"
    else:
        return "green"

for _, row in grid.iterrows():
    lat = row["lat_bin"]
    lon = row["lon_bin"]
    risk = row["risk_prob"]

    folium.Rectangle(
        bounds=[
            [lat, lon],
            [lat + 0.5, lon + 0.5]
        ],
        color=risk_color(risk),
        fill=True,
        fill_opacity=0.6
    ).add_to(m)

m.save(OUT)
print("Saved to:", OUT)