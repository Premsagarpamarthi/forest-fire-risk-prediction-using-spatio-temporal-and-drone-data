import pandas as pd
import joblib
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/rf_quick.pkl")

# Load dataset
df = pd.read_csv("data/processed_viirs.csv")

# 🔥 Feature Engineering (same as training)
df = pd.get_dummies(df, columns=["season"])

# Features + target
X = df.drop(columns=["lat", "lon", "date", "label"])
y = df["label"]

# Split
X_test = X[df["year"] == 2024]
y_test = y[df["year"] == 2024]

# Align columns with model
X_test = X_test.reindex(columns=model.feature_names_in_, fill_value=0)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Plot
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Satellite Model ROC Curve")
plt.legend()

plt.show()