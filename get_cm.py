import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix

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
    preds = model.predict(images, verbose=0)
    preds = (preds > 0.5).astype(int)
    y_true.extend(labels.numpy())
    y_pred.extend(preds.flatten())

cm = confusion_matrix(y_true, y_pred)
print("CUSTOM_CM_START")
print(cm)
print("CUSTOM_CM_END")
