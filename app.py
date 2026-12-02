import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2

app = Flask(__name__)
CORS(app) # Allow external applications to call this API

# Load the best model trained in this session
MODEL_PATH = "/content/models/best_model.keras"
if os.path.exists(MODEL_PATH):
    # Reconstruct/Load ResNet50 mapping preprocess_input custom object if needed
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"preprocess_input": preprocess_input}
    )
    print("Best model successfully loaded!")
else:
    print("Error: Model file not found. Please train/save the model first.")

CLASS_NAMES = ['NORMAL', 'PNEUMONIA']
IMG_SIZE = 224

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Read image bytes and convert to opencv image format
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Resize to match training specifications
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Prepare dimensions (1, 224, 224, 3)
        img_tensor = np.expand_dims(img_rgb, axis=0)

        # Get model prediction
        prediction = model.predict(img_tensor)[0][0]
        
        # Interpret results based on 0.5 threshold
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

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'Chest X-Ray Pneumonia Flask API is running!'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
