import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
import threading
import time

# Load model
model = joblib.load("model.pkl")

# Voice engine
def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run).start()

# Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

sentence = ""
last_prediction = ""
last_time = time.time()

while True:
    ret, frame = cap.read()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    prediction = ""

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            prediction = model.predict([landmarks])[0]

            # Add to sentence
            if prediction != last_prediction:
                current_time = time.time()

                if current_time - last_time > 2:
                    sentence += prediction + " "
                    speak(prediction)
                    last_prediction = prediction
                    last_time = current_time

    # Display prediction
    cv2.putText(
        frame,
        "Sign: " + prediction,
        (30,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    # Display sentence
    cv2.rectangle(frame, (0,400), (640,480), (0,0,0), -1)

    cv2.putText(
        frame,
        sentence,
        (10,450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    cv2.imshow("Sign Language AI", frame)

    key = cv2.waitKey(1)

    # Press C to clear sentence
    if key == ord("c"):
        sentence = ""

    # Press Q to quit
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()