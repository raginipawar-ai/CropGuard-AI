
"""
CropGuard AI - Crop Recommendation Prediction
Automatically saves predictions in history database.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from utils.history_manager import save_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "crop_recommendation_model.pkl"
FEATURES_PATH = PROJECT_ROOT / "models" / "crop_features.json"


def predict_crop(N, P, K, temperature, humidity, ph, rainfall):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Crop recommendation model not found. Train it first."
        )

    model = joblib.load(MODEL_PATH)

    with open(FEATURES_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    input_values = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }

    input_data = pd.DataFrame(
        [[input_values[feature] for feature in features]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]
    confidence = float(max(probabilities) * 100)

    # Automatically save prediction in database
    save_history(
        module="Crop Recommendation",
        input_data=input_values,
        result=str(prediction),
        confidence=confidence
    )

    return prediction, confidence


if __name__ == "__main__":

    crop, confidence = predict_crop(
        N=90,
        P=42,
        K=43,
        temperature=20.8,
        humidity=82,
        ph=6.5,
        rainfall=202.9
    )

    print("=" * 45)
    print("CROPGUARD AI - CROP RECOMMENDATION")
    print("=" * 45)
    print("Recommended Crop:", crop)
    print(f"Model Confidence: {confidence:.2f}%")
    print("=" * 45)
    print("Prediction automatically saved in history!")
