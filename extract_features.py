
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

DATASET = "dataset"
OUTPUT = "processed_dataset.csv"

mp_hands = mp.solutions.hands

def get_features(hand):
    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    # Make coordinates relative to the wrist
    points -= points[0]

    # Normalize hand size
    scale = np.max(np.linalg.norm(points[:, :2], axis=1))

    if scale < 1e-6:
        return None

    points /= scale
    return points.flatten()

data = []

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
) as hands:

    for label in sorted(os.listdir(DATASET)):
        folder = os.path.join(DATASET, label)

        if not os.path.isdir(folder):
            continue

        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)
            image = cv2.imread(path)

            if image is None:
                continue

            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            result = hands.process(image)

            if not result.multi_hand_landmarks:
                continue

            features = get_features(
                result.multi_hand_landmarks[0]
            )

            if features is not None:
                data.append(list(features) + [label])

columns = [f"f{i}" for i in range(63)] + ["label"]

df = pd.DataFrame(data, columns=columns)
df.to_csv(OUTPUT, index=False)

print("Feature extraction completed!")
print("Total samples:", len(df))
