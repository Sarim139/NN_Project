import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# =========================
# SETTINGS
# =========================

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# =========================
# DATA GENERATORS
# =========================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.25,
    horizontal_flip=True,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1./255
)

# =========================
# TRAIN DATA
# =========================

train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# =========================
# VALIDATION DATA
# =========================

val_generator = val_datagen.flow_from_directory(
    'dataset/validation',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# =========================
# LOAD MOBILENETV2
# =========================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

# =========================
# FINE TUNING
# =========================

base_model.trainable = True

for layer in base_model.layers[:-60]:
    layer.trainable = False

# =========================
# CLASSIFICATION HEAD
# =========================
x = GlobalAveragePooling2D()(base_model.output)

x = Dense(256, activation='relu')(x)

x = Dropout(0.4)(x)

x = Dense(128, activation='relu')(x)

output = Dense(1, activation='sigmoid')(x)

# =========================
# FINAL MODEL
# =========================

model = Model(
    inputs=base_model.input,
    outputs=output
)

# =========================
# COMPILE MODEL
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# EARLY STOPPING
# =========================

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

# =========================
# TRAIN MODEL
# =========================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# =========================
# SAVE MODEL
# =========================

model.save('deepfake_model.h5')

print("Model Saved Successfully")

# =========================
# PREDICTIONS
# =========================

predictions = model.predict(val_generator)

y_pred = (predictions > 0.5).astype(int)

y_true = val_generator.classes

# =========================
# METRICS
# =========================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(y_true, y_pred)

recall = recall_score(y_true, y_pred)

f1 = f1_score(y_true, y_pred)

print("\n========================")
print("MODEL PERFORMANCE")
print("========================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# =========================
# CLASSIFICATION REPORT
# =========================

report = classification_report(
    y_true,
    y_pred,
    target_names=['REAL', 'FAKE']
)

print("\nClassification Report:\n")
print(report)

# Save report
with open("classification_report.txt", "w") as f:
    f.write(report)

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['REAL', 'FAKE'],
    yticklabels=['REAL', 'FAKE']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

print("Confusion matrix saved")

# =========================
# TRAINING GRAPHS
# =========================

# Accuracy graph
plt.figure(figsize=(8,5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')

plt.legend()

plt.savefig("accuracy_graph.png")

print("Accuracy graph saved")

# Loss graph
plt.figure(figsize=(8,5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')

plt.legend()

plt.savefig("loss_graph.png")

print("Loss graph saved")

# =========================
# SAVE METRICS TO CSV
# =========================

metrics_data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Value': [accuracy, precision, recall, f1]
}

metrics_df = pd.DataFrame(metrics_data)

metrics_df.to_csv(
    'metrics.csv',
    index=False
)

print("Metrics CSV saved")
print("Training Complete")