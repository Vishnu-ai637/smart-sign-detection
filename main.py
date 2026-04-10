import cv2
import mediapipe as mp
import pyttsx3
import time
import threading
from collections import Counter

# Mediapipe Setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

prediction_buffer = []
buffer_size = 10

last_spoken = ""
cooldown = 2
last_time = 0


def speak_thread(text):
    engine = pyttsx3.init('sapi5')
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def speak(text):
    global last_spoken, last_time

    current_time = time.time()

    if text != "Detecting..." and text != last_spoken and (current_time - last_time > cooldown):
        threading.Thread(target=speak_thread, args=(text,)).start()
        last_spoken = text
        last_time = current_time


def detect_sign(landmarks):

    thumb_tip = landmarks[4].y
    thumb_ip = landmarks[3].y

    index_tip = landmarks[8].y
    middle_tip = landmarks[12].y
    ring_tip = landmarks[16].y
    pinky_tip = landmarks[20].y

    index_pip = landmarks[6].y
    middle_pip = landmarks[10].y
    ring_pip = landmarks[14].y
    pinky_pip = landmarks[18].y

    # GOOD
    if (thumb_tip < thumb_ip and
        index_tip > index_pip and
        middle_tip > middle_pip and
        ring_tip > ring_pip and
        pinky_tip > pinky_pip):
        return "GOOD"

    # STOP
    if (index_tip < index_pip and
        middle_tip < middle_pip and
        ring_tip < ring_pip and
        pinky_tip < pinky_pip):
        return "STOP"

    # PEACE
    if (index_tip < index_pip and
        middle_tip < middle_pip and
        ring_tip > ring_pip and
        pinky_tip > pinky_pip):
        return "PEACE"

    # HELLO
    if (index_tip < index_pip and
        middle_tip < middle_pip):
        return "HELLO"

    return "Detecting..."


while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    sign_text = ""

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                img,
                handLms,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = handLms.landmark
            sign = detect_sign(landmarks)

            prediction_buffer.append(sign)

            if len(prediction_buffer) > buffer_size:
                prediction_buffer.pop(0)

            sign_text = Counter(prediction_buffer).most_common(1)[0][0]

            speak(sign_text)

    cv2.rectangle(img, (0,0), (640,80), (0,0,0), -1)

    cv2.putText(
        img,
        sign_text,
        (30,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Sign Language Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()