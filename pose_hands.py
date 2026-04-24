import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        display_text = ""

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

                # Get hand label (Left / Right)
                hand_label = results.multi_handedness[idx].classification[0].label

                mp_draw.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                lm = hand_landmarks.landmark

                fingers = []

                # ---------------- THUMB (FIXED LOGIC) ----------------
                if hand_label == "Right":
                    if lm[4].x < lm[3].x:
                        fingers.append("THUMB")
                else:  # Left hand
                    if lm[4].x > lm[3].x:
                        fingers.append("THUMB")

                # ---------------- OTHER FINGERS ----------------
                if lm[8].y < lm[6].y:
                    fingers.append("INDEX")

                if lm[12].y < lm[10].y:
                    fingers.append("MIDDLE")

                if lm[16].y < lm[14].y:
                    fingers.append("RING")

                if lm[20].y < lm[18].y:
                    fingers.append("PINKY")

                count = len(fingers)

                # ---------------- DECISION LOGIC ----------------
                if count == 0:
                    display_text = "FIST"

                elif count == 5:
                    display_text = "PALM"

                elif count == 1:
                    display_text = f"{fingers[0]} UP"

                else:
                    display_text = f"{count} FINGERS UP"

        # ---------------- DISPLAY TEXT ----------------
        cv2.putText(
            image,
            display_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),  # RED
            2
        )

        cv2.imshow("Finger Detection", image)

        if cv2.waitKey(10) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()