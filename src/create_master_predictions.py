import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_with_future_label.csv"
MODEL = ROOT / "models" / "rf_quick.pkl"
OUT = ROOT / "data" / "final_risk_predictions.csv"

CHUNK_SIZE = 100000  # safe for Mac

print("Loading trained model...")
model = joblib.load(MODEL)

print("Starting chunked prediction...")

reader = pd.read_csv(
    DATA,
    usecols=["lat", "lon", "date", "season", "is_day", "grid_id", "future_label"],
    parse_dates=["date"],
    chunksize=CHUNK_SIZE
)

first = True
total = 0

for chunk in reader:

    # Drop target
    X = chunk.drop(columns=["future_label"])

    # One-hot encode
    X = pd.get_dummies(X).fillna(0)
    X = X.reindex(columns=model.feature_names_in_, fill_value=0)

    # Predict
    chunk["risk_prob"] = model.predict_proba(X)[:, 1]

    # Save only required columns
    out_df = chunk[["lat", "lon", "date", "risk_prob"]]

    if first:
        out_df.to_csv(OUT, index=False, mode="w")
        first = False
    else:
        out_df.to_csv(OUT, index=False, mode="a", header=False)

    total += len(out_df)
    print("Processed:", total)

print("Done. Saved to:", OUT)