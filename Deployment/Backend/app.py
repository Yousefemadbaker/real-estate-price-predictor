"""Flask API for the House Price Prediction project."""

from __future__ import annotations

import logging
import math
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from flask import Flask, jsonify, request
from flask_cors import CORS


BASE_DIR = Path(__file__).resolve().parent

# On Vercel (and most serverless platforms) the project folder is read-only.
# Only /tmp is writable, so the model is extracted there.
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/tmp"))
MODEL_PATH = MODEL_DIR / "best_house_price_model.pkl"
MODEL_ARCHIVE_PATH = BASE_DIR / "best_house_price_model.pkl.zip"
MODEL_ARCHIVE_MEMBER = "best_house_price_model.pkl"

# The submitted model was trained/saved with scikit-learn 1.9.1.
# requirements.txt pins that exact version to avoid pickle compatibility issues.
EXPECTED_SKLEARN_VERSION = "1.9.1"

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


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("house-price-api")


def ensure_model_file() -> None:
    """Extract the model from its compressed archive when needed.

    The compressed archive keeps the model below GitHub's ordinary 100 MB
    single-file limit. Extraction is streamed to avoid loading 188 MB into RAM.
    """
    if MODEL_PATH.is_file():
        return

    # Allow a plain (already extracted) model next to the code as a fallback.
    local_model = BASE_DIR / MODEL_ARCHIVE_MEMBER
    if local_model.is_file():
        return

    if not MODEL_ARCHIVE_PATH.is_file():
        raise FileNotFoundError(
            "The trained model is missing. Expected either "
            f"'{local_model.name}' or '{MODEL_ARCHIVE_PATH.name}' in {BASE_DIR}."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(MODEL_ARCHIVE_PATH, "r") as archive:
            try:
                source_info = archive.getinfo(MODEL_ARCHIVE_MEMBER)
            except KeyError as exc:
                raise RuntimeError(
                    f"'{MODEL_ARCHIVE_MEMBER}' was not found inside "
                    f"'{MODEL_ARCHIVE_PATH.name}'."
                ) from exc

            # Avoid path traversal and extract only the expected model file.
            if Path(source_info.filename).name != MODEL_ARCHIVE_MEMBER:
                raise RuntimeError("Unexpected model archive member name.")

            temporary_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".tmp")
            with archive.open(source_info, "r") as source, temporary_path.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            temporary_path.replace(MODEL_PATH)
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(f"Could not extract the trained model: {exc}") from exc


def resolve_model_path() -> Path:
    """Return the path of the model file that should be loaded."""
    if MODEL_PATH.is_file():
        return MODEL_PATH
    return BASE_DIR / MODEL_ARCHIVE_MEMBER


# A different scikit-learn version may still load the pickle, so only warn.
if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
    logger.warning(
        "Expected scikit-learn %s but found %s. Loading may fail or predictions "
        "may differ; install Backend/requirements.txt to match.",
        EXPECTED_SKLEARN_VERSION,
        sklearn.__version__,
    )

ensure_model_file()

try:
    # mmap_mode='r' can reduce memory use for arrays in compatible joblib files.
    model = joblib.load(resolve_model_path(), mmap_mode="r")
except Exception as exc:  # fail fast so the hosting platform reports a clear startup error
    logger.exception("Model loading failed")
    raise RuntimeError(
        "Could not load the saved model. Install the versions in Backend/requirements.txt "
        "and confirm that best_house_price_model.pkl is the original trained model."
    ) from exc

FEATURES = list(getattr(model, "feature_names_in_", []))
if not FEATURES:
    raise RuntimeError(
        "The model does not expose feature_names_in_. "
        "The Backend model file may not be the expected trained Pipeline."
    )

matched_numeric_features = set(FEATURES).intersection(NUMERIC_FEATURES)
if not matched_numeric_features:
    logger.warning("No numeric fields matched the predefined numeric feature list.")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# For a public prediction API that does not use cookies/authentication, '*' is
# acceptable for a student demo. It can be restricted to the frontend URL later.
origins_setting = os.getenv("FRONTEND_ORIGINS", "*").strip()
allowed_origins: str | list[str]
if not origins_setting or origins_setting == "*":
    allowed_origins = "*"
else:
    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in origins_setting.split(",")
        if origin.strip()
    ]
CORS(app, resources={r"/*": {"origins": allowed_origins}})


@app.get("/")
def home():
    return jsonify(
        {
            "message": "House Price Prediction API is running",
            "status": "ok",
            "endpoints": ["/health", "/features", "/predict"],
        }
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": model is not None,
            "feature_count": len(FEATURES),
        }
    )


@app.get("/features")
def get_features():
    return jsonify({"features": FEATURES})


@app.post("/predict")
def predict():
    data: Any = request.get_json(silent=True)

    if not isinstance(data, dict) or not data:
        return jsonify({"error": "Send the property details as a non-empty JSON object."}), 400

    missing_features = [
        feature
        for feature in FEATURES
        if feature not in data or data[feature] is None or str(data[feature]).strip() == ""
    ]
    if missing_features:
        return (
            jsonify(
                {
                    "error": "Some required property details are missing.",
                    "missing": missing_features,
                }
            ),
            400,
        )

    row: dict[str, float | str] = {}
    for feature in FEATURES:
        value = data[feature]

        if feature in NUMERIC_FEATURES:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                return jsonify({"error": f"'{feature}' must be a valid number."}), 400

            if not math.isfinite(numeric_value):
                return jsonify({"error": f"'{feature}' must be a finite number."}), 400
            row[feature] = numeric_value
        else:
            text_value = str(value).strip()
            if not text_value:
                return jsonify({"error": f"'{feature}' cannot be empty."}), 400
            row[feature] = text_value

    try:
        input_frame = pd.DataFrame([row], columns=FEATURES)
        predicted_price = float(model.predict(input_frame)[0])
        if not math.isfinite(predicted_price):
            raise ValueError("The model returned a non-finite prediction.")

        return jsonify({"predicted_price": predicted_price, "currency": "INR"})
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the backend logs for details."}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
