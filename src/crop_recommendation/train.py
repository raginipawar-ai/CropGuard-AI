
"""
CropGuard AI - Crop Recommendation Model
Algorithm: Random Forest Classifier
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "crop_recommendation.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

MODEL_PATH = MODELS_DIR / "crop_recommendation_model.pkl"
FEATURES_PATH = MODELS_DIR / "crop_features.json"
REPORT_PATH = ASSETS_DIR / "crop_classification_report.txt"
MATRIX_PATH = ASSETS_DIR / "crop_confusion_matrix.csv"

RANDOM_SEED = 42

# Expected dataset columns
FEATURE_COLUMNS = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

TARGET_COLUMN = "label"


def train_crop_model():

    print("=" * 60)
    print("CROPGUARD AI - CROP RECOMMENDATION TRAINING")
    print("=" * 60)

    # 1. Check dataset
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("\nLoading dataset...")
    df = pd.read_csv(DATASET_PATH)

    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())

    # 2. Validate columns
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # 3. Clean data
    df = df[required_columns].copy()

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if df.duplicated().any():
        print("Removing duplicate rows...")
        df = df.drop_duplicates()

    # 4. Separate features and target
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    print("\nTotal records:", len(df))
    print("Total crop categories:", y.nunique())
    print("Crop names:", sorted(y.unique()))

    # 5. Split data: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # 6. Build Random Forest model
    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # 7. Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL EVALUATION")
    print("-" * 40)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # 8. Save model and supporting files
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    with open(FEATURES_PATH, "w", encoding="utf-8") as file:
        json.dump(FEATURE_COLUMNS, file, indent=4)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    pd.DataFrame(
        cm,
        index=model.classes_,
        columns=model.classes_
    ).to_csv(MATRIX_PATH)

    print("\nSUCCESS! MODEL TRAINING COMPLETED.")
    print("Model saved:", MODEL_PATH)
    print("Features saved:", FEATURES_PATH)
    print("Report saved:", REPORT_PATH)
    print("Confusion matrix saved:", MATRIX_PATH)

    return model


if __name__ == "__main__":
    train_crop_model()
