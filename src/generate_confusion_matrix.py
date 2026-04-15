import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

print("CONFUSION MATRIX SCRIPT STARTED")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_with_future_label.csv"
MODEL = ROOT / "models" / "rf_quick.pkl"
OUT_IMG = ROOT / "models" / "confusion_matrix.png"

df = pd.read_csv(DATA)
df = df.sample(100000, random_state=42)

y = df["future_label"].astype(int)

drop_cols = [
    "future_label",
    "frp",
    "brightness",
    "frp_high",
    "bright_high",
    "date"
]

X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

obj_cols = X.select_dtypes(include=["object"]).columns.tolist()
if obj_cols:
    X = pd.get_dummies(X, columns=obj_cols, drop_first=True)

X = X.fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load(MODEL)
X_test = X_test.reindex(columns=model.feature_names_in_, fill_value=0)

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT_IMG)

print("Confusion Matrix saved at:", OUT_IMG)