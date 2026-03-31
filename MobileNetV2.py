import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os

# ============== PATHS ==============
BASE = r"C:\DL_Dataset _test\Dataset_Split"
OUTPUT = r"C:\DL_Dataset _test\Model_Output_MobileNetV2"
os.makedirs(OUTPUT, exist_ok=True)

# ============== PARAMETERS ==============
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 100
LR = 0.0003

# ============== DATA GENERATORS ==============
datagen = ImageDataGenerator(rescale=1./255)

train_gen = datagen.flow_from_directory(
    os.path.join(BASE, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    color_mode="rgb"
)

val_gen = datagen.flow_from_directory(
    os.path.join(BASE, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    color_mode="rgb"
)

test_gen = datagen.flow_from_directory(
    os.path.join(BASE, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    color_mode="rgb",
    shuffle=False
)

# ============== MobileNetV2 MODEL ==============
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Freeze layers

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),

    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.4),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(train_gen.num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============== CALLBACKS ==============
callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=4, min_lr=1e-6, verbose=1)
]

# ============== TRAIN MODEL ==============
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ============== SAVE MODEL ==============
model_path = os.path.join(OUTPUT, "MobileNetV2_ASL.h5")
model.save(model_path)
print("\n🎉 Model Saved At:", model_path)

# ============== TRAIN / VAL ACCURACY ==============
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]

print(f"\n📌 Train Accuracy: {train_acc*100:.2f}%")
print(f"📌 Validation Accuracy: {val_acc*100:.2f}%")

# ============== TEST ACCURACY ==============
test_loss, test_acc = model.evaluate(test_gen)
print(f"\n🏁 TEST Accuracy: {test_acc*100:.2f}%")

# ============== SAVE HISTORY ==============
with open(os.path.join(OUTPUT, "training_history.json"), "w") as f:
    json.dump(history.history, f)

# ============== SMOOTHING FUNCTION ==============
def smooth_curve(points, factor=0.8):
    smoothed = []
    for p in points:
        if smoothed:
            smoothed.append(smoothed[-1] * factor + p * (1 - factor))
        else:
            smoothed.append(p)
    return smoothed

# ============== PLOT ACCURACY ==============
plt.figure(figsize=(10,6))
plt.plot(smooth_curve(history.history['accuracy']), label="Train")
plt.plot(smooth_curve(history.history['val_accuracy']), label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MobileNetV2 Accuracy Curve")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT, "accuracy_curve.png"))
plt.show()

# ============== PLOT LOSS ==============
plt.figure(figsize=(10,6))
plt.plot(smooth_curve(history.history['loss']), label="Train Loss")
plt.plot(smooth_curve(history.history['val_loss']), label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MobileNetV2 Loss Curve")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT, "loss_curve.png"))
plt.show()

# ============== CONFUSION MATRIX ==============
print("\n📊 Generating Confusion Matrix...")

pred = model.predict(test_gen)
y_pred = np.argmax(pred, axis=1)
y_true = test_gen.classes
labels = list(test_gen.class_indices.keys())

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(14,12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix - MobileNetV2")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig(os.path.join(OUTPUT, "confusion_matrix.png"))
plt.show()

# ============== CLASSIFICATION REPORT ==============
report = classification_report(y_true, y_pred, target_names=labels)
print("\n📄 Classification Report:\n")
print(report)

with open(os.path.join(OUTPUT, "classification_report.txt"), "w") as f:
    f.write(report)

print("\n✅ All outputs saved in:", OUTPUT)
