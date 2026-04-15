import gradio as gr
import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model("models/fire_detector_model.h5")

def predict(image):
    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)[0][0]

    # 🔥 Correct label mapping
    if pred > 0.5:
        return {"✅ No Fire": 1.0}
    else:
        return {"🔥 Fire": 1.0}
# UI
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=1),
    title="🔥 Forest Fire Detection System",
    description="Upload an image to detect wildfire"
)

interface.launch()