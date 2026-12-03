
import cv2
import mediapipe as mp
import numpy as np
import joblib

model = joblib.load("models/alphabet_model.pkl")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def get_features(hand):
    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    points -= points[0]

    scale = np.max(np.linalg.norm(points[:, :2], axis=1))

    if scale < 1e-6:
        return None

    points /= scale
    return points.flatten().reshape(1, -1)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        letter = "No hand detected"

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            features = get_features(hand)

            if features is not None:
                letter = model.predict(features)[0]

        cv2.putText(
            frame,
            "ASL Letter: " + str(letter),
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("ASL Alphabet Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
