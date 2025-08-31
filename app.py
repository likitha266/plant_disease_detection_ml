from flask import Flask, render_template, request, redirect, send_from_directory, url_for
import numpy as np
import json
import uuid
import tensorflow as tf
import os

# ----------------------------------------------------
# 1. Create the Flask app FIRST
# ----------------------------------------------------
app = Flask(__name__)

# ----------------------------------------------------
# 2. Load model and labels
# ----------------------------------------------------
from tensorflow.keras.models import load_model

model = load_model("models/plant_disease_recog_model_pwp.keras")

 'Apple___Black_rot',
 'Apple___Cedar_apple_rust',
 'Apple___healthy',
 'Background_without_leaves',
 'Blueberry___healthy',
 'Cherry___Powdery_mildew',
 'Cherry___healthy',
 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
 'Corn___Common_rust',
 'Corn___Northern_Leaf_Blight',
 'Corn___healthy',
 'Grape___Black_rot',
 'Grape___Esca_(Black_Measles)',
 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
 'Grape___healthy',
 'Orange___Haunglongbing_(Citrus_greening)',
 'Peach___Bacterial_spot',
 'Peach___healthy',
 'Pepper,_bell___Bacterial_spot',
 'Pepper,_bell___healthy',
 'Potato___Early_blight',
 'Potato___Late_blight',
 'Potato___healthy',
 'Raspberry___healthy',
 'Soybean___healthy',
 'Squash___Powdery_mildew',
 'Strawberry___Leaf_scorch',
 'Strawberry___healthy',
 'Tomato___Bacterial_spot',
 'Tomato___Early_blight',
 'Tomato___Late_blight',
 'Tomato___Leaf_Mold',
 'Tomato___Septoria_leaf_spot',
 'Tomato___Spider_mites Two-spotted_spider_mite',
 'Tomato___Target_Spot',
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato___Tomato_mosaic_virus',
 'Tomato___healthy']

with open("plant_disease.json", 'r') as file:
    plant_disease = json.load(file)

# ----------------------------------------------------
# 3. Routes
# ----------------------------------------------------
@app.route('/uploadimages/<path:filename>')
def uploaded_images(filename):
    return send_from_directory('./uploadimages', filename)

@app.route('/', methods=['GET'])
def home():
    return render_template('home.html')

# ----------------------------------------------------
# 4. Prediction helper functions
# ----------------------------------------------------
def extract_features(image):
    image = tf.keras.utils.load_img(image, target_size=(161, 161))
    feature = tf.keras.utils.img_to_array(image)
    feature = feature / 255.0
    feature = np.expand_dims(feature, axis=0)
    return feature

def model_predict(image):
    img = extract_features(image)
    prediction = model.predict(img)
    prediction_label = plant_disease[prediction.argmax()]
    return prediction_label

# ----------------------------------------------------
# 5. Upload endpoint
# ----------------------------------------------------
@app.route('/upload/', methods=['POST', 'GET'])
def uploadimage():
    if request.method == "POST":
        image = request.files['img']
        os.makedirs("uploadimages", exist_ok=True)
        temp_name = f"uploadimages/temp_{uuid.uuid4().hex}_{image.filename}"
        image.save(temp_name)

        prediction = model_predict(temp_name)
        return render_template(
            'home.html',
            result=True,
            imagepath=f'/{temp_name}',
            prediction=prediction
        )
    else:
        return redirect('/')

# ----------------------------------------------------
# 6. Run app
# ----------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
