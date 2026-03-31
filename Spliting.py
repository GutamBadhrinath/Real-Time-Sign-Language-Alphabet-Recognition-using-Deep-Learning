import os
import shutil
import random

# === PATHS ===
SOURCE_DIR = r"C:\DL_Dataset _test\Preprocessed_Images"
OUTPUT_DIR = r"C:\DL_Dataset _test\Dataset_Split"

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# Create output directories
for folder in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# Loop through each class folder (A–Z)
for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)
    if not os.path.isdir(class_path):
        continue
    
    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # Create class folders inside train/val/test
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, class_name), exist_ok=True)

    # Copy files
    for img in train_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(OUTPUT_DIR, "train", class_name)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(OUTPUT_DIR, "val", class_name)
        )

    for img in test_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(OUTPUT_DIR, "test", class_name)
        )

    print(f"Class {class_name}: Train={len(train_images)}, Val={len(val_images)}, Test={len(test_images)}")

print("\n🎉 Dataset splitting complete!")
print(f"New dataset is saved at: {OUTPUT_DIR}")
