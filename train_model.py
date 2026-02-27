import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import json
import os

# ================== CONFIG ==================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
FINE_TUNE_EPOCHS = 10
LEARNING_RATE = 1e-4
FINE_TUNE_LR = 1e-5

DATASET_DIR = "dataset/train"

# ================== DATA ====================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,        # 80% train, 20% validation
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

NUM_CLASSES = train_data.num_classes
print(f"✅ Number of classes: {NUM_CLASSES}")

# ============ SAVE CLASS NAMES ============
with open("class_names.json", "w") as f:
    json.dump(train_data.class_indices, f)

print("✅ class_names.json saved")

# ================== MODEL ==================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze base model (phase 1)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================== TRAIN ==================
print("🚀 Starting training (Phase 1)...")
model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)

# =============== FINE TUNING ===============
print("🔧 Fine-tuning model (Phase 2)...")
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=FINE_TUNE_LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    epochs=FINE_TUNE_EPOCHS,
    validation_data=val_data
)

# ================== SAVE ===================
os.makedirs("model", exist_ok=True)
model.save("model/plant_disease_detector.h5")

print("🎉 Training complete!")
print("📁 Saved files:")
print(" - model/plant_disease_detector.h5")
print(" - class_names.json")
