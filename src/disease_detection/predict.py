
"""
CropGuard AI - Plant Disease Prediction
Uses trained CNN model and saves results in history.
"""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from utils.history_manager import save_history


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "plant_disease_cnn.h5"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"

IMAGE_SIZE = (128, 128)


def load_model_and_classes():
    """Load trained CNN model and class names."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Plant disease model not found.")

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError("Class names JSON file not found.")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    # Support list or dictionary class-name formats
    if isinstance(class_names, dict):
        class_names = list(class_names.values())

    if not isinstance(class_names, list):
        raise ValueError("Invalid class_names.json format.")

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            "Number of class names does not match model output classes."
        )

    return model, class_names


def preprocess_image(image_path):
    """Resize and normalize the input plant image."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32) / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def predict_disease(image_path):
    """Predict plant disease and save result in history."""

    model, class_names = load_model_and_classes()

    processed_image = preprocess_image(image_path)

    predictions = model.predict(processed_image, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    disease_name = str(class_names[predicted_index])

    confidence = float(predictions[predicted_index] * 100)

    # Save prediction in SQLite history
    save_history(
        module="Plant Disease Detection",
        input_data={
            "image_name": Path(image_path).name
        },
        result=disease_name,
        confidence=confidence
    )

    return disease_name, confidence


if __name__ == "__main__":

    print("=" * 45)
    print("CROPGUARD AI - PLANT DISEASE DETECTION")
    print("=" * 45)

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter plant image path: ").strip().strip('"')

    try:
        disease, confidence = predict_disease(image_path)

        print("\nPREDICTION RESULT")
        print("-" * 30)
        print("Detected Disease:", disease)
        print(f"Model Confidence: {confidence:.2f}%")
        print("\nPrediction automatically saved in history!")

    except Exception as error:
        print(f"\nPrediction failed: {error}")

    print("\n" + "=" * 45)
