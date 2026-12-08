
import json
from pathlib import Path
import tensorflow as tf

DATASET_DIR = Path(
    r"C:\Users\hp\Downloads\archive (1)\PlantVillageDataset\PlantVillage"
)

MODEL_PATH = Path("models/plant_disease_cnn.h5")
OUTPUT_PATH = Path("models/disease_class_names.json")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Check dataset
if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

# Collect class names in the same sorted order used during training
class_names = []

for folder in sorted(DATASET_DIR.iterdir()):
    if folder.is_dir():
        has_images = any(
            f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            for f in folder.iterdir()
        )
        if has_images:
            class_names.append(folder.name)

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained CNN model not found.")

# Check model output classes
model = tf.keras.models.load_model(MODEL_PATH)
model_classes = model.output_shape[-1]

if len(class_names) != model_classes:
    raise ValueError(
        f"Mismatch! Dataset classes: {len(class_names)}, "
        f"Model classes: {model_classes}"
    )

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

print("SUCCESS! Class names JSON created.")
print("Total classes:", len(class_names))
print("Saved at:", OUTPUT_PATH)
