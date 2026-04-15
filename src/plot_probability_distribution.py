import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "final_risk_predictions.csv"

print("Loading predictions...")
df = pd.read_csv(DATA)

plt.figure()
plt.hist(df["risk_prob"], bins=30)
plt.title("Distribution of Predicted Fire Risk Probability")
plt.xlabel("Risk Probability")
plt.ylabel("Frequency")
plt.savefig(ROOT / "models" / "probability_distribution.png")
plt.close()

print("Saved: probability_distribution.png")