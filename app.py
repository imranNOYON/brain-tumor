from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import cv2
from PIL import Image
import json
import pickle

app = Flask(__name__)

# ===== Load all models =====
models = {
    "CNN": tf.keras.models.load_model("cnn_model.h5"),
    "AlexNet": tf.keras.models.load_model("alexnet_model.h5"),
    "VGG16": tf.keras.models.load_model("vgg16_model.h5"),
    "Ensemble": tf.keras.models.load_model("ensemble_model.h5"),
    "GAN_Discriminator": tf.keras.models.load_model("gan_discriminator.h5"),
}

# ✅ Confirm models are loaded
for name in models.keys():
    print(f"✅ {name} model loaded successfully!")

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Load ensemble weights (optional)
try:
    with open("ensemble_weights.json", "r") as f:
        ensemble_weights = json.load(f)
except FileNotFoundError:
    ensemble_weights = None

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Match your training labels
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

# ===== Preprocess image =====
def preprocess_image(img_path):
    try:
        img = Image.open(img_path).convert('L')  # grayscale
        img = img.resize((150, 150))
        img_array = np.array(img)
        img_array = cv2.equalizeHist(img_array)  # histogram equalization
        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

# ===== Home Page: Form Submission =====
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Collect patient info
        patient_name = request.form.get("name")
        patient_age = request.form.get("age")
        patient_gender = request.form.get("gender")
        patient_id = request.form.get("patient_id")

        # Check file
        if 'file' not in request.files or request.files['file'].filename == '':
            return "No file uploaded", 400

        file = request.files['file']
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Save patient info in session-like dictionary
        patient_data = {
            "name": patient_name,
            "age": patient_age,
            "gender": patient_gender,
            "patient_id": patient_id,
            "image_path": filepath
        }

        # Preprocess image
        img_array = preprocess_image(filepath)
        if img_array is None:
            return "Error processing image", 400

        # ===== Ensemble Weighted Prediction =====
        if ensemble_weights:
            ensemble_sum = np.zeros(len(class_names))
            for name, model in models.items():
                preds = model.predict(img_array)[0]
                weight = ensemble_weights.get(name, 1.0)
                ensemble_sum += np.array(preds) * weight
            final_class = np.argmax(ensemble_sum)
            final_prediction = class_names[final_class]
        else:
            votes = []
            for name, model in models.items():
                preds = model.predict(img_array)
                class_index = np.argmax(preds, axis=1)[0] if preds.ndim > 1 else int(preds[0][0] > 0.5)
                votes.append(class_names[class_index])
            final_prediction = max(set(votes), key=votes.count)

        patient_data["prediction"] = final_prediction

        # Redirect to results page with patient data
        return render_template("result.html", patient=patient_data)

    return render_template("index.html")
    

if __name__ == "__main__":
    app.run(debug=True)
