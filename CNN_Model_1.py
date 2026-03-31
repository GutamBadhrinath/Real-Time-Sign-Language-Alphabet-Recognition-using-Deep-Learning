import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os

# === PATHS ===
BASE = r"C:\DL_Dataset _test\Dataset_Split"
OUTPUT = r"C:\DL_Dataset _test\Model_Output_CNN"
os.makedirs(OUTPUT, exist_ok=True)

# === PARAMETERS ===
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 100
LR = 0.0003

# === DATA GENERATORS ===
datagen = ImageDataGenerator(rescale=1./255)

train_gen = datagen.flow_from_directory(
    os.path.join(BASE, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_mode="categorical"
)

val_gen = datagen.flow_from_directory(
    os.path.join(BASE, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_mode="categorical"
)

test_gen = datagen.flow_from_directory(
    os.path.join(BASE, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_mode="categorical",
    shuffle=False        # IMPORTANT for confusion matrix
)

# === MODEL ===
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.3),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.4),

    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(train_gen.num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# === CALLBACKS ===
callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=4, min_lr=1e-6, verbose=1)
]

# === TRAIN MODEL ===
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# === SAVE MODEL ===
model_path = os.path.join(OUTPUT, "asl_cnn_model.h5")
model.save(model_path)
print("\n🎉 Model Saved At:", model_path)

# === PRINT TRAIN / VAL ACCURACY ===
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
print(f"\n📌 Train Accuracy: {train_acc*100:.2f}%")
print(f"📌 Validation Accuracy: {val_acc*100:.2f}%")

# === TEST ACCURACY ===
test_loss, test_acc = model.evaluate(test_gen)
print(f"\n🏁 TEST Accuracy: {test_acc*100:.2f}%")

# === SAVE HISTORY ===
with open(os.path.join(OUTPUT, "training_history.json"), "w") as f:
    json.dump(history.history, f)

# === SMOOTHING FUNCTION ===
def smooth_curve(points, factor=0.8):
    smoothed = []
    for p in points:
        if smoothed:
            smoothed.append(smoothed[-1] * factor + p * (1 - factor))
        else:
            smoothed.append(p)
    return smoothed

# === PLOTS ===
plt.figure(figsize=(10,6))
plt.plot(smooth_curve(history.history['accuracy']), label='Train')
plt.plot(smooth_curve(history.history['val_accuracy']), label='Validation')
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT, "accuracy_curve.png"))
plt.show()

plt.figure(figsize=(10,6))
plt.plot(smooth_curve(history.history['loss']), label='Train Loss')
plt.plot(smooth_curve(history.history['val_loss']), label='Validation Loss')
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT, "loss_curve.png"))
plt.show()

# === CONFUSION MATRIX ===
print("\n📊 Generating Confusion Matrix...")

pred = model.predict(test_gen)
y_pred = np.argmax(pred, axis=1)
y_true = test_gen.classes
labels = list(test_gen.class_indices.keys())

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(14,12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix (Test Data)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig(os.path.join(OUTPUT, "confusion_matrix.png"))
plt.show()

# === CLASSIFICATION REPORT ===
report = classification_report(y_true, y_pred, target_names=labels)
print("\n📄 Classification Report:\n")
print(report)

with open(os.path.join(OUTPUT, "classification_report.txt"), "w") as f:
    f.write(report)

print("\n✅ All outputs saved in:", OUTPUT)
