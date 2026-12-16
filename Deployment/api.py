import os
import logging

import joblib
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS
from huggingface_hub import HfApi, hf_hub_download


# ==============================
# Flask Configuration
# ==============================

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==============================
# Hugging Face Configuration
# ==============================

REPO_ID = "Yousefemadbakr/real-estate-price-mode"


# ==============================
# Load Model from Hugging Face
# ==============================

def load_model():

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="model"
    )

    model_files = [
        f for f in files
        if f.endswith((".pkl", ".joblib"))
    ]

    if not model_files:
        raise FileNotFoundError(
            "No model file found on Hugging Face"
        )

    model_filename = model_files[0]

    logger.info(f"Downloading model: {model_filename}")

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=model_filename,
        repo_type="model"
    )

    loaded_model = joblib.load(model_path)

    logger.info("Model loaded successfully")

    return loaded_model


model = load_model()


# ==============================
# Home Route
# ==============================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "success",
        "message": "House Price Prediction API is running"
    })


# ==============================
# Health Route
# ==============================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


# ==============================
# Prediction Route
# ==============================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "error": "Invalid or missing JSON data"
            }), 400

        features = [
            "POSTED_BY",
            "UNDER_CONSTRUCTION",
            "RERA",
            "BHK_NO.",
            "BHK_OR_RK",
            "SQUARE_FT",
            "READY_TO_MOVE",
            "RESALE",
            "ADDRESS",
            "LONGITUDE",
            "LATITUDE"
        ]

        input_data = {
            "POSTED_BY": data.get("posted_by"),
            "UNDER_CONSTRUCTION": data.get("under_construction"),
            "RERA": data.get("rera"),
            "BHK_NO.": data.get("bhk_no"),
            "BHK_OR_RK": data.get("bhk_or_rk"),
            "SQUARE_FT": data.get("square_ft"),
            "READY_TO_MOVE": data.get("ready_to_move"),
            "RESALE": data.get("resale"),
            "ADDRESS": data.get("address"),
            "LONGITUDE": data.get("longitude"),
            "LATITUDE": data.get("latitude")
        }

        missing = [
            key for key, value in input_data.items()
            if value is None
        ]

        if missing:
            return jsonify({
                "error": "Missing fields",
                "fields": missing
            }), 400

        df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(df)

        return jsonify({
            "status": "success",
            "predicted_price": float(prediction[0]),
            "currency": "INR Lakhs"
        })

    except Exception as e:

        logger.exception("Prediction failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500