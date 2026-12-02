import numpy as np
import joblib
import pandas as pd
from tensorflow.keras.models import load_model

from config import MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS


def load_model_and_scaler():
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def prepare_input(form_data):
    values = []
    for feature in FEATURE_COLUMNS:

        value = float(form_data.get(feature))

        values.append(value)
    data = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    return data

def predict_sepsis(form_data):
    model, scaler = load_model_and_scaler()
    input_data = prepare_input(form_data)
    scaled_data = scaler.transform(input_data)
    sequence = np.repeat(scaled_data, 5, axis=0).reshape(1, 5, scaled_data.shape[1])
    prediction = model.predict(sequence)
    risk6 = float(prediction[0][0])
    return {
        "risk6": round(risk6 * 100, 2)
    }
