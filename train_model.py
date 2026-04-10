import os
import cv2
import numpy as np
import mediapipe as mp
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

data = []
labels = []

DATA_DIR = "data"

for label in os.listdir(DATA_DIR):
    folder = os.path.join(DATA_DIR, label)

    for img_path in os.listdir(folder):

        img = cv2.imread(os.path.join(folder, img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = hands.process(img_rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                landmarks = []

                for lm in hand_landmarks.landmark:
                    landmarks.append(lm.x)
                    landmarks.append(lm.y)

                data.append(landmarks)
                labels.append(label)

print("Training model...")

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)

print("Accuracy:", score)

joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")