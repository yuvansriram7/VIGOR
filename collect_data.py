import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from features import extract_features

GESTURES = [
    "FORWARD",
    "BACKWARD",
    "LEFT",
    "RIGHT",
    "STOP",
    "AUTO"
]

SAMPLES_PER_GESTURE = 150

os.makedirs("data", exist_ok=True)

file_path = "data/gestures.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

with open(file_path, "w", newline="") as file:
    writer = csv.writer(file)

    for gesture in GESTURES:

        print(f"\nPrepare gesture: {gesture}")
        input("Press ENTER when ready...")

        count = 0

        while count < SAMPLES_PER_GESTURE:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:

                hand = results.multi_hand_landmarks[0]

                features = extract_features(hand)

                writer.writerow([gesture] + features.tolist())

                count += 1

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

            cv2.putText(
                frame,
                f"{gesture}: {count}/{SAMPLES_PER_GESTURE}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("VIGOR Data Collection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                exit()

cap.release()
hands.close()
cv2.destroyAllWindows()

print("\nData collection complete!")
print(f"Saved to: {file_path}")