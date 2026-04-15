import pandas as pd
import joblib
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/rf_quick.pkl")

# Load test data
df = pd.read_csv("data/test_risk_predictions.csv")

X = df.drop(columns=["future_label"])
y = df["future_label"]

# Predict probabilities
y_prob = model.predict_proba(X)[:, 1]

# ROC
fpr, tpr, _ = roc_curve(y, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Satellite Model ROC Curve")
plt.legend()
plt.show()