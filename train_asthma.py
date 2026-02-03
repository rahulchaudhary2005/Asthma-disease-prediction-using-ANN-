import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==================================================
# LOAD DATASET
# ==================================================

df = pd.read_csv("../datasets/synthetic_asthama_dataset_cleaned.csv")

print("\n===== DATA PREVIEW =====")
print(df.head())
print("\nDataset shape:", df.shape)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# ==================================================
# DROP UNWANTED COLUMNS
# ==================================================

df = df.drop(
    columns=["Allergies", "Comorbidities", "Asthma_Control_Level"],
    errors="ignore"
)

# ==================================================
# INPUT / OUTPUT SEPARATION
# ==================================================

# Inputs: 2nd column to 2nd last column
X = df.iloc[:, 1:-1]

# Target
y = df["Has_Asthma"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)

# ==================================================
# CORRELATION HEATMAP (INPUT FEATURES ONLY)
# ==================================================

corr = X.corr()

plt.figure(figsize=(12, 8))
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap (Input Features Only)")
plt.tight_layout()
plt.show()

# ==================================================
# FEATURE SCALING (MANDATORY FOR ANN)
# ==================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================================================
# TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==================================================
# ANN MODEL
# ==================================================

model = Sequential([
    Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

print("\n===== TRAINING ANN MODEL =====")

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ==================================================
# MODEL EVALUATION
# ==================================================

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
print("\n===== MODEL PERFORMANCE =====")
print("ANN Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Asthma ANN")
plt.show()

# ==================================================
# SAVE MODEL (AI BOOT COMPATIBLE)
# ==================================================

os.makedirs("../models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": list(X.columns)
    },
    "../models/asthma.pkl"
)

print("\n✅ Model saved successfully as models/asthma.pkl")

# ==================================================
# TERMINAL-BASED USER INPUT & PREDICTION
# ==================================================

def predict_from_terminal():
    print("\n===================================")
    print("      ASTHMA PREDICTION SYSTEM      ")
    print("===================================\n")

    data = joblib.load("../models/asthma.pkl")
    model = data["model"]
    scaler = data["scaler"]
    features = data["features"]

    user_inputs = []

    print("Enter the following symptom values:")
    print("(Use 0 = No, 1 = Yes for binary symptoms)\n")

    for feature in features:
        while True:
            try:
                value = float(input(f"{feature}: "))
                user_inputs.append(value)
                break
            except ValueError:
                print("❌ Invalid input. Please enter a number.")

    user_inputs = np.array(user_inputs).reshape(1, -1)
    user_inputs = scaler.transform(user_inputs)

    prob = model.predict(user_inputs)[0][0]
    prediction = 1 if prob >= 0.5 else 0

    print("\n===================================")
    if prediction == 1:
        print("⚠️  RESULT: ASTHMA DETECTED")
    else:
        print("✅ RESULT: NO ASTHMA DETECTED")

    print(f"Confidence: {round(prob * 100, 2)} %")
    print("===================================\n")


# ==================================================
# RUN TERMINAL PREDICTION
# ==================================================

predict_from_terminal()
