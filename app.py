from flask import Flask, request, render_template_string
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

model = tf.keras.models.load_model("models/fire_detector_model.h5")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>🔥 Fire Detection</title>
</head>
<body style="text-align:center; font-family:Arial;">
    <h1>🔥 Forest Fire Detection</h1>
    <form method="post" enctype="multipart/form-data">
        <input type="file" name="file">
        <br><br>
        <input type="submit" value="Predict">
    </form>
    <h2>{{ result }}</h2>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        file = request.files["file"]
        img = Image.open(file).resize((224, 224))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        pred = model.predict(img)[0][0]

        if pred > 0.5:
            result = f"✅ No Fire ({pred*100:.2f}%)"
        else:
            result = f"🔥 Fire Detected ({(1-pred)*100:.2f}%)"

    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(debug=True)