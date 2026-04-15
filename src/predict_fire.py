import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

MODEL_PATH = "models/fire_detector_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

def predict(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    print("\n==============================")
    print("🔥 FIRE DETECTION RESULT")
    print("==============================")

    if prediction > 0.5:
        print(f"Prediction : NO FIRE ✅")
        print(f"Confidence : {prediction*100:.2f}%")
    else:
        print(f"Prediction : FIRE 🔥")
        print(f"Confidence : {(1-prediction)*100:.2f}%")

    print("==============================\n")

# 🔥 LOOP FOR MULTIPLE IMAGES
while True:
    path = input("Enter image path (or type 'exit'): ")

    if path.lower() == "exit":
        break

    if not os.path.exists(path):
        print("❌ File not found\n")
        continue

    predict(path)