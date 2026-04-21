import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("models/fire_detector_model.h5")

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/drone_dataset/FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/test",
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)


test_ds = test_ds.apply(tf.data.experimental.ignore_errors())

y_true = []
y_pred = []

for images, labels in test_ds:
    preds = model.predict(images)
    preds = (preds > 0.5).astype(int)

    y_true.extend(labels.numpy())
    y_pred.extend(preds.flatten())

for images, labels in test_ds:
    preds = model.predict(images)
    preds = (preds > 0.5).astype(int)

    y_true.extend(labels.numpy())
    y_pred.extend(preds.flatten())

cm = confusion_matrix(y_true, y_pred)
print("CONFUSION MATRIX:")
print(cm)

disp = ConfusionMatrixDisplay(cm)
disp.plot(cmap="Greens")

plt.title("Drone CNN Confusion Matrix")
plt.savefig("models/confusion_matrix.png")
print("Saved matrix to models/confusion_matrix.png")