import joblib
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS
from huggingface_hub import hf_hub_download

app = Flask(__name__)
CORS(app)

# Download model from Hugging Face
MODEL_PATH = hf_hub_download(
    repo_id="Yousefemadbakr/real-estate-price-mode",
    filename="best_house_price_model.pkl"
)

model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "House Price Prediction API is running"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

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

        df = pd.DataFrame([input_data], columns=features)

        prediction = model.predict(df)

        return jsonify({
            "status": "success",
            "predicted_price": float(prediction[0]),
            "currency": "INR Lakhs"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500