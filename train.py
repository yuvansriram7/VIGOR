import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


DATA_FILE = "data/gestures.csv"
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "gesture_model.pkl")


data = pd.read_csv(DATA_FILE, header=None)

labels = data.iloc[:, 0]
features = data.iloc[:, 1:]

X = features.values
y = labels.values


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n==============================")
print("VIGOR GESTURE CLASSIFIER")
print("==============================")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


os.makedirs(MODEL_DIR, exist_ok=True)

with open(MODEL_FILE, "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
print(f"Model location: {MODEL_FILE}")