""" 
Flask API for the House Price Prediction project.
Optimized for Vercel deployment.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import threading
import urllib.request

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from flask import Flask, jsonify, request
from flask_cors import CORS


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILENAME = "best_house_price_model.pkl"

# Vercel allows writing files inside /tmp.
# Local execution uses the Backend directory by default.
MODEL_DIR = Path(
    os.getenv(
        "MODEL_DIR",
        "/tmp" if os.getenv("VERCEL") else str(BASE_DIR)
    )
)

MODEL_PATH = MODEL_DIR / MODEL_FILENAME

LOCAL_MODEL_PATH = BASE_DIR / MODEL_FILENAME

MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://huggingface.co/Yousefemadbakr/real-estate-price-mode/resolve/main/best_house_price_model.pkl"
)

# Set this environment variable to the exact sklearn version
# used when the model was trained, if known.
EXPECTED_SKLEARN_VERSION = os.getenv(
    "EXPECTED_SKLEARN_VERSION",
    ""
).strip()


# =========================================================
# 2. FEATURES
# =========================================================

NUMERIC_FEATURES = {
    "UNDER_CONSTRUCTION",
    "RERA",
    "BHK_NO.",
    "SQUARE_FT",
    "READY_TO_MOVE",
    "RESALE",
    "LONGITUDE",
    "LATITUDE",
}


# =========================================================
# 3. LOGGING
# =========================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("house-price-api")


# =========================================================
# 4. FLASK APPLICATION
# =========================================================

app = Flask(__name__)

app.config["JSON_SORT_KEYS"] = False

# Enable CORS for frontend communication.

origins_setting = os.getenv("FRONTEND_ORIGINS", "*").strip()

if not origins_setting or origins_setting == "*":
    allowed_origins = "*"
else:
    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in origins_setting.split(",")
        if origin.strip()
    ]

CORS(
    app,
    resources={
        r"/*": {
            "origins": allowed_origins
        }
    }
)


# =========================================================
# 5. MODEL STATE
# =========================================================

model = None

FEATURES = []

model_lock = threading.Lock()


# =========================================================
# 6. RESOLVE MODEL PATH
# =========================================================

def resolve_model_path() -> Path:
    """
    Find the model file.

    Priority:
    1. MODEL_PATH
    2. Local model file
    """

    if MODEL_PATH.is_file():
        return MODEL_PATH

    if LOCAL_MODEL_PATH.is_file():
        return LOCAL_MODEL_PATH

    return MODEL_PATH


# =========================================================
# 7. DOWNLOAD MODEL FROM HUGGING FACE
# =========================================================

def ensure_model_file() -> Path:
    """
    Download the trained model from Hugging Face
    if it does not already exist.
    """

    existing_path = resolve_model_path()

    if existing_path.is_file():
        logger.info("Using existing model: %s", existing_path)
        return existing_path

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = MODEL_PATH.with_suffix(
        MODEL_PATH.suffix + ".tmp"
    )

    logger.info("Downloading model from Hugging Face...")

    try:

        request_obj = urllib.request.Request(
            MODEL_URL,
            headers={
                "User-Agent": "House-Price-Prediction-API"
            }
        )

        with urllib.request.urlopen(
            request_obj,
            timeout=120
        ) as source:

            with temporary_path.open("wb") as target:

                shutil.copyfileobj(
                    source,
                    target,
                    length=1024 * 1024
                )

        if not temporary_path.exists():
            raise RuntimeError("Downloaded model file was not created.")

        if temporary_path.stat().st_size == 0:
            raise RuntimeError("Downloaded model file is empty.")

        # Detect an accidental Git LFS pointer instead of the model.
        with temporary_path.open("rb") as downloaded_file:
            first_bytes = downloaded_file.read(100)

        if first_bytes.startswith(b"version https://git-lfs.github.com/spec"):
            raise RuntimeError(
                "Hugging Face returned a Git LFS pointer instead of the model."
            )

        # Move the completed file into its final location.
        temporary_path.replace(MODEL_PATH)

        logger.info(
            "Model downloaded successfully. Size: %.2f MB",
            MODEL_PATH.stat().st_size / (1024 * 1024)
        )

        return MODEL_PATH

    except Exception as exc:

        temporary_path.unlink(missing_ok=True)

        logger.exception("Model download failed")

        raise RuntimeError(
            f"Could not download the trained model: {exc}"
        ) from exc


# =========================================================
# 8. LOAD TRAINED MODEL
# =========================================================

def load_model():
    """
    Load the trained machine learning model.
    The model is cached after the first successful load.
    """

    global model
    global FEATURES

    if model is not None:
        return model

    with model_lock:

        if model is not None:
            return model

        logger.info("Loading House Price Prediction model...")

        model_file = ensure_model_file()

        try:

            loaded_model = joblib.load(model_file)

            loaded_features = list(
                getattr(
                    loaded_model,
                    "feature_names_in_",
                    []
                )
            )

            if not loaded_features:
                raise RuntimeError(
                    "The model does not contain feature_names_in_. "
                    "Please verify the trained model file."
                )

            # Check sklearn compatibility when the expected version
            # is explicitly configured.
            if EXPECTED_SKLEARN_VERSION:

                if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:

                    raise RuntimeError(
                        f"Scikit-learn version mismatch. "
                        f"Expected {EXPECTED_SKLEARN_VERSION}, "
                        f"found {sklearn.__version__}."
                    )

            model = loaded_model
            FEATURES = loaded_features

            logger.info(
                "Model loaded successfully."
            )

            logger.info(
                "Scikit-learn version: %s",
                sklearn.__version__
            )

            logger.info(
                "Model features: %s",
                FEATURES
            )

            return model

        except Exception as exc:

            logger.exception("Model loading failed")

            raise RuntimeError(
                "Could not load the saved model. "
                "Check the model file and the installed "
                "scikit-learn version."
            ) from exc


# =========================================================
# 9. HOME ENDPOINT
# =========================================================

@app.get("/")
def home():

    return jsonify({

        "message": "House Price Prediction API is running",

        "status": "ok",

        "project": "House Price Prediction",

        "framework": "Flask",

        "endpoints": [
            "/",
            "/health",
            "/features",
            "/predict"
        ]

    }), 200


# =========================================================
# 10. HEALTH CHECK ENDPOINT
# =========================================================

@app.get("/health")
def health():

    try:

        loaded_model = load_model()

        return jsonify({

            "status": "healthy",

            "model_loaded": loaded_model is not None,

            "feature_count": len(FEATURES),

            "sklearn_version": sklearn.__version__

        }), 200

    except Exception as exc:

        logger.exception("Health check failed")

        return jsonify({

            "status": "unhealthy",

            "model_loaded": False,

            "error": str(exc)

        }), 503


# =========================================================
# 11. FEATURES ENDPOINT
# =========================================================

@app.get("/features")
def get_features():

    try:

        load_model()

        return jsonify({

            "features": FEATURES,

            "feature_count": len(FEATURES)

        }), 200

    except Exception as exc:

        logger.exception("Features endpoint failed")

        return jsonify({

            "error": str(exc)

        }), 503


# =========================================================
# 12. PREDICTION ENDPOINT
# =========================================================

@app.post("/predict")
def predict():

    try:

        loaded_model = load_model()

        data: Any = request.get_json(silent=True)

        # Validate JSON input.

        if not isinstance(data, dict) or not data:

            return jsonify({

                "error": "Send property details as a non-empty JSON object."

            }), 400

        # Check missing features.

        missing_features = [

            feature

            for feature in FEATURES

            if (
                feature not in data
                or data[feature] is None
                or str(data[feature]).strip() == ""
            )

        ]

        if missing_features:

            return jsonify({

                "error": "Some required property details are missing.",

                "missing": missing_features

            }), 400

        # Prepare input data.

        row = {}

        for feature in FEATURES:

            value = data[feature]

            if feature in NUMERIC_FEATURES:

                try:

                    numeric_value = float(value)

                except (TypeError, ValueError):

                    return jsonify({

                        "error": f"'{feature}' must be a valid number."

                    }), 400

                if not math.isfinite(numeric_value):

                    return jsonify({

                        "error": f"'{feature}' must be a finite number."

                    }), 400

                row[feature] = numeric_value

            else:

                text_value = str(value).strip()

                if not text_value:

                    return jsonify({

                        "error": f"'{feature}' cannot be empty."

                    }), 400

                row[feature] = text_value

        # Convert input into DataFrame.

        input_frame = pd.DataFrame(

            [row],

            columns=FEATURES

        )

        logger.info(
            "Received prediction request."
        )

        # Predict property price.

        prediction = loaded_model.predict(input_frame)

        predicted_price = float(prediction[0])

        if not math.isfinite(predicted_price):

            raise ValueError(
                "The model returned an invalid prediction."
            )

        logger.info(
            "Prediction completed successfully: %s",
            predicted_price
        )

        return jsonify({

            "success": True,

            "predicted_price": predicted_price,

            "currency": "INR",

            "message": "Property price predicted successfully."

        }), 200

    except Exception:

        logger.exception("Prediction failed")

        return jsonify({

            "success": False,

            "error": "Prediction failed. Check backend logs for details."

        }), 500


# =========================================================
# 13. ERROR HANDLERS
# =========================================================

@app.errorhandler(404)
def not_found(error):

    return jsonify({

        "error": "Endpoint not found."

    }), 404


@app.errorhandler(405)
def method_not_allowed(error):

    return jsonify({

        "error": "HTTP method not allowed."

    }), 405


@app.errorhandler(500)
def internal_server_error(error):

    logger.exception("Internal server error")

    return jsonify({

        "error": "Internal server error."

    }), 500


# =========================================================
# 14. LOCAL DEVELOPMENT
# =========================================================

if __name__ == "__main__":

    port = int(
        os.getenv("PORT", "5000")
    )

    logger.info(
        "Starting House Price Prediction API on port %s",
        port
    )

    app.run(

        host="0.0.0.0",

        port=port,

        debug=False

    )
