# train_labelstudio_yolov8.py
import shutil
from pathlib import Path
import yaml
from ultralytics import YOLO

# ========================
# CONFIGURATION
# ========================
LABEL_STUDIO_DIR = Path("./project-5-at-2025-08-12-16-37-44058077")  # folder with images/, labels/, and classes.txt
DATASET_DIR = Path("dataset")          # YOLOv8 formatted dataset output
MODEL_WEIGHTS = "./runs/segment/train2/weights/best.pt"           # or "best.pt"/"last.pt" to continue training
EPOCHS = 100
BATCH_SIZE = 24
IMAGE_SIZE = 640

# ========================
# STEP 1: CHECK FOLDERS
# ========================
images_dir = LABEL_STUDIO_DIR / "images"
labels_dir = LABEL_STUDIO_DIR / "labels"

if not images_dir.exists() or not labels_dir.exists():
    raise FileNotFoundError("❌ 'images' or 'labels' folder not found in dataset!")

# ========================
# STEP 2: CREATE YOLOv8 STRUCTURE
# ========================
for split in ["train", "val"]:
    (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

# ========================
# STEP 3: SPLIT DATA (95/5)
# ========================
all_images = list(images_dir.glob("*.*"))
split_idx = int(0.95 * len(all_images))

for i, img_path in enumerate(all_images):
    split = "train" if i < split_idx else "val"

    label_path = labels_dir / (img_path.stem + ".txt")
    if not label_path.exists():
        print(f"⚠️ Missing label for {img_path.name}, skipping.")
        continue

    shutil.copy(img_path, DATASET_DIR / "images" / split / img_path.name)
    shutil.copy(label_path, DATASET_DIR / "labels" / split / label_path.name)

# ========================
# STEP 4: CREATE data.yaml
# ========================
classes_file = LABEL_STUDIO_DIR / "classes.txt"
if not classes_file.exists():
    raise FileNotFoundError("❌ 'classes.txt' not found! Label Studio YOLO export should have it.")

with open(classes_file, "r") as f:
    class_names = [line.strip() for line in f if line.strip()]

data_yaml = {
    "path": str(DATASET_DIR.resolve()),
    "train": "images/train",
    "val": "images/val",
    "nc": len(class_names),
    "names": class_names
}

with open("data.yaml", "w") as f:
    yaml.dump(data_yaml, f)

# ========================
# STEP 5: TRAIN
# ========================
print(f"🚀 Training from {MODEL_WEIGHTS}...")
model = YOLO(MODEL_WEIGHTS)

model.train(
    data="data.yaml",
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    workers=4,
    device=0
)

print("✅ Training complete!")
