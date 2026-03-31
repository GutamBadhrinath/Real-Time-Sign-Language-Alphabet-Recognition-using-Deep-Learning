import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk
import pyttsx3
import enchant

# === PATH TO MODEL ===
MODEL_PATH = r"C:\DL_Dataset _test\Model_Output_MobileNetV2\MobileNetV2_ASL.h5"
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# === CONFIGURATION ===
IMG_SIZE = 128
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
dictionary = enchant.Dict("en_US")

# === INITIALIZE ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# === GLOBAL VARIABLES ===
sentence = ""
current_char = ""
suggestions = ["", "", "", ""]

# === FUNCTIONS ===
def speak_text():
    if sentence.strip():
        engine.say(sentence)
        engine.runAndWait()

def clear_text():
    global sentence, current_char, suggestions
    sentence = ""
    current_char = ""
    suggestions = ["", "", "", ""]
    update_labels()

def update_labels():
    global suggestions

    # Guarantee always 4 suggestion elements
    while len(suggestions) < 4:
        suggestions.append("")
    suggestions = suggestions[:4]

    char_label.config(text=f"Character : {current_char}")
    sentence_label.config(text=f"Sentence : {sentence}")
    for i in range(4):
        suggestion_buttons[i].config(text=suggestions[i])

def use_suggestion(index):
    global sentence
    if index < len(suggestions) and suggestions[index]:
        sentence = suggestions[index]
        update_labels()

def predict_gesture(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    class_id = np.argmax(preds)
    conf = np.max(preds)
    return labels[class_id], conf

# === GUI APPLICATION ===
root = tk.Tk()
root.title("Sign Language To Text Conversion")
root.geometry("1300x720")

Label(root, text="Sign Language To Text Conversion", font=("Courier", 28, "bold")).place(x=340, y=10)
video_panel = Label(root)
video_panel.place(x=80, y=70, width=480, height=360)
skeleton_panel = Label(root)
skeleton_panel.place(x=680, y=100, width=400, height=400)

char_label = Label(root, text="Character : ", font=("Courier", 22, "bold"))
char_label.place(x=100, y=460)
sentence_label = Label(root, text="Sentence : ", font=("Courier", 22, "bold"))
sentence_label.place(x=100, y=520)
Label(root, text="Suggestions :", fg="red", font=("Courier", 22, "bold")).place(x=100, y=590)

suggestion_buttons = []
x_pos = 350
for i in range(4):
    b = Button(root, text="", font=("Courier", 18), width=10, command=lambda idx=i: use_suggestion(idx))
    b.place(x=x_pos, y=590)
    x_pos += 180
    suggestion_buttons.append(b)

Button(root, text="Clear", font=("Courier", 20), command=clear_text).place(x=1150, y=600)
Button(root, text="Speak", font=("Courier", 20), command=speak_text).place(x=1250, y=600)

cap = cv2.VideoCapture(0)

def video_loop():
    global current_char, sentence, suggestions

    ret, frame = cap.read()
    if not ret:
        root.after(10, video_loop)
        return

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    skeleton = np.ones((h, w, 3), dtype=np.uint8) * 255
    detected = False

    if results.multi_hand_landmarks:
        # Use only the first (largest) hand
        largest_hand = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(
            skeleton, largest_hand, mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=2)
        )

        # Compute bounding box
        x_coords = [lm.x for lm in largest_hand.landmark]
        y_coords = [lm.y for lm in largest_hand.landmark]
        x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
        y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
        x_min, y_min = max(0, x_min - 40), max(0, y_min - 40)
        x_max, y_max = min(w, x_max + 40), min(h, y_max + 40)

        crop = skeleton[y_min:y_max, x_min:x_max]
        if crop.size > 0:
            # Ensure square crop with padding
            h_c, w_c, _ = crop.shape
            diff = abs(h_c - w_c)
            if h_c > w_c:
                pad = ((0, 0), (diff // 2, diff - diff // 2), (0, 0))
            else:
                pad = ((diff // 2, diff - diff // 2), (0, 0), (0, 0))
            crop = np.pad(crop, pad, mode='constant', constant_values=255)

            char, conf = predict_gesture(crop)
            detected = True

            if conf > 0.95:  # higher threshold
                if char == "Z":  # space gesture
                    if not sentence.endswith(" "):
                        sentence += " "
                else:
                    current_char = char
                    if not sentence.endswith(char):
                        sentence += char

                # Word suggestions
                word = sentence.split()[-1] if sentence.strip() else ""
                if word:
                    sugg = dictionary.suggest(word)
                    suggestions = sugg[:4] if sugg else ["", "", "", ""]
                else:
                    suggestions = ["", "", "", ""]

    if not detected:
        current_char = ""

    # Convert for GUI display
    frame_img = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    skeleton_img = ImageTk.PhotoImage(image=Image.fromarray(skeleton))
    video_panel.imgtk = frame_img
    video_panel.config(image=frame_img)
    skeleton_panel.imgtk = skeleton_img
    skeleton_panel.config(image=skeleton_img)

    update_labels()
    root.after(10, video_loop)

video_loop()
root.mainloop()

cap.release()
cv2.destroyAllWindows()
