import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/rf_quick.pkl")

# Load dataset
df = pd.read_csv("data/processed_viirs.csv")

# 🔥 Feature Engineering (MATCH TRAINING)

# One-hot encode season
df = pd.get_dummies(df, columns=["season"])

# Drop non-used columns (match training)
drop_cols = ["lat", "lon", "date", "label"]
X = df.drop(columns=drop_cols)
y = df["label"]

# Split
X_test = X[df["year"] == 2024]
y_test = y[df["year"] == 2024]

# Align columns with model
X_test = X_test.reindex(columns=model.feature_names_in_, fill_value=0)

# Predict
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)
disp.plot(cmap="Blues")

plt.title("Satellite Model Confusion Matrix")
plt.show()