import cv2
import mediapipe as mp
import numpy as np
import os

# === INPUT / OUTPUT PATHS ===
DATASET_PATH = r"C:\DL_Dataset _test\Dataset"   # Source dataset folder (can contain subfolders)
OUTPUT_PATH = r"C:\DL_Dataset _test\Preprocessed_Images"    # Output folder for processed images
os.makedirs(OUTPUT_PATH, exist_ok=True)

# === Setup Mediapipe ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,                 # Detect up to 2 hands if visible
    min_detection_confidence=0.4
)

print("🔹 Starting Mediapipe preprocessing...")

processed = 0
detected = 0

# === Helper function to process single image ===
def process_image(image_path, output_path):
    global detected
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not read: {image_path}")
        return False

    # Convert BGR → RGB for Mediapipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    # Create plain white background (same size)
    skeleton = np.ones_like(image) * 255

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                skeleton,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3),  # green lines
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=3, circle_radius=2)   # red dots
            )
        detected += 1
        print(f"✅ Hand detected: {os.path.basename(image_path)}")
    else:
        print(f"⚠️ No hand detected: {os.path.basename(image_path)}")

    # Save output image
    cv2.imwrite(output_path, skeleton)
    return True


# === Traverse all folders and process all images ===
for root, dirs, files in os.walk(DATASET_PATH):
    for file_name in files:
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            input_path = os.path.join(root, file_name)
            relative_path = os.path.relpath(input_path, DATASET_PATH)
            output_path = os.path.join(OUTPUT_PATH, relative_path)

            # Ensure output subfolder exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            if process_image(input_path, output_path):
                processed += 1

hands.close()

print("\n🎯 Processing complete!")
print(f"📸 Total images processed: {processed}")
print(f"🤚 Hands successfully detected in: {detected}")
print(f"💾 Output images saved in: {OUTPUT_PATH}")
