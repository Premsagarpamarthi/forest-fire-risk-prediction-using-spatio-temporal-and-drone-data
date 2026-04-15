import pandas as pd
import folium
from folium.plugins import HeatMap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "test_risk_predictions.csv"
OUT = ROOT / "maps" / "heat_risk_map.html"

print("Loading data...")
df = pd.read_csv(DATA)

# Sample for performance
df = df.sample(20000, random_state=42)

# Heatmap data format: [lat, lon, weight]
heat_data = [
    [row["lat"], row["lon"], row["risk_prob"]]
    for _, row in df.iterrows()
]

m = folium.Map(location=[20, 78], zoom_start=3)

HeatMap(
    heat_data,
    radius=8,
    blur=6,
    min_opacity=0.4
).add_to(m)

m.save(OUT)
print("Heatmap saved to:", OUT)