import os
import urllib.request
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2

app = Flask(__name__)
CORS(app)

# Configure local model paths
MODEL_DIR = "/content/models" if os.path.exists("/content") else "models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")

# URL hosting our model weights
MODEL_DOWNLOAD_URL = "https://huggingface.co/sanjayion09/medical-resnet50/resolve/main/best_model.keras"

# Global variable to track initialization errors
init_status = "Uninitialized"

def download_model():
    global init_status
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading model from {MODEL_DOWNLOAD_URL}...")
        try:
            urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, MODEL_PATH)
            print("Download completed successfully!")
            init_status = "Weights Downloaded Successfully"
        except Exception as e:
            init_status = f"Failed to download weights: {str(e)}"
            print(init_status)
    else:
        init_status = "Weights already exist locally"

download_model()

try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"preprocess_input": preprocess_input}
    )
    init_status += " | Model Loaded Successfully!"
    print("Model loaded successfully!")
except Exception as e:
    init_status += f" | Error loading model: {str(e)}"
    print(f"Error loading model: {str(e)}")

CLASS_NAMES = ['NORMAL', 'PNEUMONIA']
IMG_SIZE = 224

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Chest X-Ray Pneumonia Flask API is running!',
        'status': init_status
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = np.expand_dims(img_rgb, axis=0)
        prediction = model.predict(img_tensor)[0][0]
        label = CLASS_NAMES[1] if prediction >= 0.5 else CLASS_NAMES[0]
        confidence = float(prediction) if prediction >= 0.5 else float(1.0 - prediction)
        return jsonify({
            'prediction': label,
            'probability': float(prediction),
            'confidence': confidence,
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Fallback route to catch diagnostic issues with 404
@app.errorhandler(404)
def page_not_found(e):
    return jsonify({
        'error': 'Route not found on Flask backend.',
        'requested_url': request.url,
        'available_endpoints': ['/', '/predict'],
        'init_status': init_status
    }), 404

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
