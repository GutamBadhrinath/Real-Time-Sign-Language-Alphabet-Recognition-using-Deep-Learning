import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm

# === INPUT / OUTPUT PATHS ===
DATASET_PATH = r"C:\DL_Dataset _test\Dataset"          # Source dataset folder
OUTPUT_PATH = r"C:\DL_Dataset _test\Preprocessed_Images"  # Output folder
os.makedirs(OUTPUT_PATH, exist_ok=True)

# === Setup Mediapipe ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.4
)

print("🔹 Starting Mediapipe preprocessing...\n")

processed = 0
detected = 0

# === Helper function to process single image ===
def process_image(image_path, output_path):
    global detected
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not read: {image_path}")
        return False

    # Resize all images to 400x400
    image = cv2.resize(image, (400, 400))

    # Convert BGR → RGB for Mediapipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    # Create plain white background (same size)
    skeleton = np.ones((400, 400, 3), dtype=np.uint8) * 255

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                skeleton,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=3),  # green lines
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=3)   # green dots
            )
        detected += 1
        cv2.imwrite(output_path, skeleton)
        return True
    else:
        return False


# === Collect all images first ===
all_images = []
for root, _, files in os.walk(DATASET_PATH):
    for file_name in files:
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            input_path = os.path.join(root, file_name)
            relative_path = os.path.relpath(input_path, DATASET_PATH)
            output_path = os.path.join(OUTPUT_PATH, relative_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            all_images.append((input_path, output_path))

# === Process with progress bar ===
for input_path, output_path in tqdm(all_images, desc="Processing images", unit="img"):
    if process_image(input_path, output_path):
        processed += 1

hands.close()

# === Final summary ===
print("\n🎯 Processing complete!")
print(f"📸 Total images found: {len(all_images)}")
print(f"🤚 Hands successfully detected and saved: {detected}")
print(f"💾 Output images saved in: {OUTPUT_PATH}")
