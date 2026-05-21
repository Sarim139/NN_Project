import cv2
import numpy as np
from tensorflow.keras.models import load_model
from fuzzy_logic import fuzzy_decision

IMG_SIZE = 224

model = load_model('deepfake_model.h5')

def get_sharpness(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    return min(sharpness, 100)

def predict_image(path):

    image = cv2.imread(path)

    if image is None:
        raise ValueError("Image could not be loaded.")
    sharpness = get_sharpness(image)

    resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    resized = resized / 255.0

    resized = np.expand_dims(resized, axis=0)

    prediction = model.predict(resized)[0][0]

    confidence = prediction * 100

    fuzzy_output = fuzzy_decision(confidence, sharpness)

    if fuzzy_output > 60:
        result = "FAKE"

    elif fuzzy_output < 40:
        result = "REAL"

    else:
        result = "UNCERTAIN"

    return result, confidence, sharpness, fuzzy_output