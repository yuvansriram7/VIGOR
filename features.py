import numpy as np


def extract_features(hand_landmarks):
    landmarks = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )

    wrist = landmarks[0]
    landmarks = landmarks - wrist

    max_distance = np.max(np.linalg.norm(landmarks, axis=1))

    if max_distance > 0:
        landmarks = landmarks / max_distance

    features = landmarks.flatten()

    return features