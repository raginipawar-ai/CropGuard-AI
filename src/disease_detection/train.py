"""
Plant Disease Detection CNN Training Script for CropGuard AI.

This script trains a Convolutional Neural Network (CNN) using TensorFlow 2.15.1
and Keras to classify plant leaf diseases from images stored in:
    dataset/raw/PlantVillage/<class_name>/<image_files>

Key machine learning safeguards included:
  - Checks dataset availability before doing any work (no fake images).
  - Splits image file paths into Train / Validation / Test sets BEFORE loading
    or augmenting images to prevent data leakage.
  - Applies data augmentation ONLY to training images.
  - Saves the trained model and class names JSON inside models/.
  - Saves training curves and confusion matrix plots inside assets/.
"""

import json
import os
from pathlib import Path
import random

# Reduce TensorFlow C++ informational logs on Windows consoles.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

# Use a non-interactive backend so plots save cleanly on Windows without GUI errors.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ---------------------------------------------------------------------------
# Configuration & Windows-Compatible Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR =DATASET_DIR = Path(
    r"C:\Users\hp\Downloads\archive (1)\PlantVillageDataset\PlantVillage"
)
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

MODEL_PATH = MODELS_DIR / "plant_disease_cnn.h5"
CLASS_NAMES_PATH = MODELS_DIR / "disease_class_names.json"
TRAINING_CURVES_PATH = ASSETS_DIR / "disease_training_curves.png"
CONFUSION_MATRIX_PATH = ASSETS_DIR / "disease_confusion_matrix.png"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
RANDOM_SEED = 42
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_reproducible_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def check_dataset_availability(dataset_dir: Path = DATASET_DIR) -> tuple[bool, str]:
    """
    Verify that the PlantVillage dataset folder exists and has at least 2 classes.

    Returns:
        (is_available, message)
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return False, (
            f"Dataset folder not found at:\n  {dataset_dir}\n"
            "Please place the PlantVillage class folders inside "
            "'dataset\\raw\\PlantVillage\\' before running training."
        )

    class_dirs = sorted(item for item in dataset_dir.iterdir() if item.is_dir())
    if len(class_dirs) < 2:
        return False, (
            f"Found fewer than 2 class folders inside:\n  {dataset_dir}\n"
            "Each plant disease class must be in its own subfolder with leaf images."
        )

    non_empty_classes = []
    for class_dir in class_dirs:
        has_images = any(
            file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
            for file in class_dir.iterdir()
        )
        if has_images:
            non_empty_classes.append(class_dir.name)

    if len(non_empty_classes) < 2:
        return False, (
            f"Found fewer than 2 non-empty image class folders in:\n  {dataset_dir}\n"
            f"Supported image formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    return True, f"Dataset ready with {len(non_empty_classes)} disease classes."


def collect_image_paths_and_labels(
    dataset_dir: Path = DATASET_DIR,
) -> tuple[list[str], list[int], list[str]]:
    """
    Scan class subfolders and collect image file paths and integer labels.

    Returns:
        image_paths: List of image file path strings.
        labels:      Integer label index for each image (0 to num_classes - 1).
        class_names: Sorted list of folder/class names matching label indices.
    """
    class_dirs = sorted(item for item in dataset_dir.iterdir() if item.is_dir())
    image_paths: list[str] = []
    labels: list[int] = []
    class_names: list[str] = []

    for class_dir in class_dirs:
        files = sorted(
            file
            for file in class_dir.iterdir()
            if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            continue

        class_index = len(class_names)
        class_names.append(class_dir.name)
        for file in files:
            image_paths.append(str(file))
            labels.append(class_index)

    return image_paths, labels, class_names


def split_dataset_paths(
    image_paths: list[str],
    labels: list[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Split file paths into Train (70%), Validation (15%), and Test (15%) sets.

    Splitting file paths BEFORE loading or augmenting images prevents data
    leakage between training, validation, and test sets.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    # First split: Train vs (Validation + Test)
    temp_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths,
        labels,
        test_size=temp_ratio,
        random_state=seed,
        stratify=labels,
    )

    # Second split: divide the remaining paths into Validation and Test
    relative_test_ratio = test_ratio / temp_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=y_temp,
    )

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def _load_and_preprocess_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Read one image file from disk, resize it to 128x128, and normalize pixels to [0, 1].
    """
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    # Normalize pixel values from 0..255 into 0.0..1.0 for stable CNN training.
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def build_tf_dataset(
    paths: list[str],
    labels: list[int],
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """
    Create a TensorFlow tf.data.Dataset from file paths and labels.

    Data augmentation is applied ONLY when augment=True (training set only).
    """
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    dataset = dataset.map(_load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)

    if augment:
        # Apply random flips, slight rotations, and zoom ONLY to training batches.
        data_augmentation = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal", seed=seed),
                layers.RandomRotation(0.1, seed=seed),
                layers.RandomZoom(0.1, seed=seed),
            ],
            name="training_data_augmentation",
        )
        dataset = dataset.map(
            lambda images, batch_labels: (data_augmentation(images, training=True), batch_labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return dataset.prefetch(tf.data.AUTOTUNE)


def build_cnn_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
) -> tf.keras.Model:
    """
    Build and compile a beginner-friendly CNN model for leaf disease classification.

    Layers used:
      - Conv2D       : Extracts visual leaf patterns (spots, edges, color patches)
      - MaxPooling2D : Shrinks feature maps to keep key details and reduce cost
      - Flatten      : Converts 2D feature maps into a 1D vector
      - Dense        : Learns high-level combinations to classify diseases
      - Dropout      : Randomly turns off neurons during training to reduce overfitting
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),

            # Block 1: detect simple leaf edges and color textures
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            # Block 2: detect disease spots and lesions
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            # Block 3: detect complex disease patterns
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            # Classifier head
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="cropguard_plant_disease_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_graphs(
    history: tf.keras.callbacks.History,
    output_path: Path = TRAINING_CURVES_PATH,
) -> None:
    """Plot and save training vs validation accuracy and loss graphs in assets/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs_range = range(1, len(hist.get("accuracy", [])) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy subplot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, hist.get("accuracy", []), marker="o", label="Training Accuracy")
    plt.plot(epochs_range, hist.get("val_accuracy", []), marker="o", label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss subplot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, hist.get("loss", []), marker="o", label="Training Loss")
    plt.plot(epochs_range, hist.get("val_loss", []), marker="o", label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Render and save the test-set confusion matrix image in assets/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(6, min(18, len(class_names) * 0.8))

    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    plt.title("Plant Disease Detection - Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=8)
    plt.yticks(tick_marks, class_names, fontsize=8)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_class_names(class_names: list[str], output_path: Path = CLASS_NAMES_PATH) -> None:
    """Save the ordered list of disease class names to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(class_names, json_file, indent=2)


def train_disease_model(
    dataset_dir: Path = DATASET_DIR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict | None:
    """Run the full CNN training, evaluation, and artifact-saving workflow."""
    set_reproducible_seeds(RANDOM_SEED)

    # 1. Check dataset availability safely
    available, status_msg = check_dataset_availability(dataset_dir)
    if not available:
        print(f"[Notice] {status_msg}")
        return None

    print(f"[OK] {status_msg}")

    # 2. Collect leaf image paths from class folders
    image_paths, labels, class_names = collect_image_paths_and_labels(dataset_dir)
    num_classes = len(class_names)
    print(f"Total leaf images found : {len(image_paths)}")
    print(f"Total disease classes   : {num_classes}")

    # 3. Reproducible stratified split (70% train, 15% val, 15% test)
    splits = split_dataset_paths(image_paths, labels)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    print(f"Training images         : {len(X_train)}")
    print(f"Validation images       : {len(X_val)}")
    print(f"Testing images          : {len(X_test)}\n")

    # 4. Build tf.data pipelines (augmentation on training set ONLY)
    train_ds = build_tf_dataset(X_train, y_train, batch_size=batch_size, shuffle=True, augment=True)
    val_ds = build_tf_dataset(X_val, y_val, batch_size=batch_size, shuffle=False, augment=False)
    test_ds = build_tf_dataset(X_test, y_test, batch_size=batch_size, shuffle=False, augment=False)

    # 5. Build and summarize the CNN model
    model = build_cnn_model(num_classes=num_classes)
    model.summary()

    # 6. Train with EarlyStopping and ModelCheckpoint
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # 7. Display training and validation accuracy/loss
    hist = history.history
    print("\nTraining & Validation History (per epoch):")
    for epoch_idx in range(len(hist["accuracy"])):
        print(
            f"  Epoch {epoch_idx + 1:2d}: "
            f"train_acc={hist['accuracy'][epoch_idx]:.4f}, "
            f"val_acc={hist['val_accuracy'][epoch_idx]:.4f}, "
            f"train_loss={hist['loss'][epoch_idx]:.4f}, "
            f"val_loss={hist['val_loss'][epoch_idx]:.4f}"
        )

    # 8. Save training curves in assets/
    save_training_graphs(history, TRAINING_CURVES_PATH)
    print(f"\nSaved training curves to: {TRAINING_CURVES_PATH}")

    # 9. Save final model and class names JSON in models/
    model.save(MODEL_PATH)
    save_class_names(class_names, CLASS_NAMES_PATH)
    print(f"Saved trained model to  : {MODEL_PATH}")
    print(f"Saved class names JSON  : {CLASS_NAMES_PATH}")

    # 10. Evaluate on the unseen test set
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    print(f"\nUnseen Test Accuracy    : {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    print(f"Unseen Test Loss        : {test_loss:.4f}\n")

    # 11. Confusion Matrix and Classification Report
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.array(y_test)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
    )

    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    save_confusion_matrix_plot(cm, class_names, CONFUSION_MATRIX_PATH)
    print(f"Saved confusion matrix  : {CONFUSION_MATRIX_PATH}")

    return {
        "history": hist,
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "confusion_matrix": cm,
        "classification_report": report,
        "class_names": class_names,
    }


def main() -> None:
    """Entry point for training the CropGuard AI plant disease CNN."""
    print("=" * 75)
    print("CropGuard AI - Plant Disease Detection (CNN Training)")
    print("=" * 75)
    train_disease_model()
    print("=" * 75)


if __name__ == "__main__":
    main()
