print("SCRIPT STARTED")

import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib, json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_with_future_label.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

MODEL = MODELS / "rf_quick.pkl"
METRICS = MODELS / "metrics_quick.json"

print("Loading data...")
df = pd.read_csv(DATA, parse_dates=["date"], usecols=[
    "lat", "lon", "date", "season", "is_day",  "future_label"
])
df["year"] = df["date"].dt.year

train = df[df.year == 2023].sample(40_000, random_state=42)
test = df[df.year == 2024].sample(15_000, random_state=42)

drop = ["frp", "brightness", "frp_high", "bright_high", "date"]
train = train.drop(columns=[c for c in drop if c in train.columns])
test = test.drop(columns=[c for c in drop if c in test.columns])

y_train = train.future_label
X_train = pd.get_dummies(train.drop(columns="future_label")).fillna(0)

y_test = test.future_label
X_test = pd.get_dummies(test.drop(columns="future_label")).fillna(0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("Training model...")
model = RandomForestClassifier(n_estimators=30, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
# Save test predictions for mapping
test_copy = test.copy()
test_copy["risk_prob"] = probs

test_copy[["lat", "lon", "risk_prob", "future_label"]].to_csv(
    "data/test_risk_predictions.csv",
    index=False
)
roc = roc_auc_score(y_test, probs)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
import matplotlib.pyplot as plt

# ---------------- ROC CURVE ---------------- #
RocCurveDisplay.from_predictions(y_test, probs)
plt.title("ROC Curve (Train: 2023 → Test: 2024)")
plt.savefig(ROOT / "models" / "roc_curve.png")
plt.close()

# ---------------- CONFUSION MATRIX ---------------- #
preds = model.predict(X_test)
cm = confusion_matrix(y_test, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix (2024 Test Set)")
plt.savefig(ROOT / "models" / "confusion_matrix.png")
plt.close()
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
import matplotlib.pyplot as plt

# Confusion Matrix
preds = model.predict(X_test)
cm = confusion_matrix(y_test, preds)
ConfusionMatrixDisplay(cm).plot()
plt.title("Confusion Matrix")
plt.savefig(ROOT / "models" / "confusion_matrix.png")
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, probs)
plt.title("ROC Curve")
plt.savefig(ROOT / "models" / "roc_curve.png")
plt.close()
import numpy as np

print("Min probability:", probs.min())
print("Max probability:", probs.max())
print("Unique probability count:", len(np.unique(probs)))

# Random baseline comparison
random_probs = np.random.rand(len(y_test))
from sklearn.metrics import roc_auc_score
print("Random ROC:", roc_auc_score(y_test, random_probs))
print("Model ROC:", roc)

joblib.dump(model, MODEL)
json.dump({"roc_auc": roc}, open(METRICS, "w"), indent=2)

print("DONE ✅ ROC AUC:", roc)
