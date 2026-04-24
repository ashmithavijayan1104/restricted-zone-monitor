import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Timing control
last_jump_time = 0
jump_delay = 0.5

ducking = False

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

                hand_label = results.multi_handedness[idx].classification[0].label

                mp_draw.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                lm = hand_landmarks.landmark
                fingers = []

                # -------- THUMB FIX --------
                if hand_label == "Right":
                    if lm[4].x < lm[3].x:
                        fingers.append("THUMB")
                else:
                    if lm[4].x > lm[3].x:
                        fingers.append("THUMB")

                # -------- OTHER FINGERS --------
                if lm[8].y < lm[6].y:
                    fingers.append("INDEX")
                if lm[12].y < lm[10].y:
                    fingers.append("MIDDLE")
                if lm[16].y < lm[14].y:
                    fingers.append("RING")
                if lm[20].y < lm[18].y:
                    fingers.append("PINKY")

                count = len(fingers)

                # -------- GESTURE DETECTION --------
                if count == 0:
                    display_text = "FIST"

                elif "INDEX" in fingers and count <= 2:
                    display_text = "INDEX UP"

                else:
                    display_text = "OTHER"

        # -------- GAME CONTROL --------
        current_time = time.time()

        # JUMP (Index finger)
        if display_text == "INDEX UP":
            if current_time - last_jump_time > jump_delay:
                pyautogui.keyDown("space")
                pyautogui.keyUp("space")
                last_jump_time = current_time

        # DUCK (Fist)
        elif display_text == "FIST":
            if not ducking:
                pyautogui.keyDown("down")
                ducking = True

        # RELEASE (anything else)
        else:
            if ducking:
                pyautogui.keyUp("down")
                ducking = False

        # -------- DISPLAY --------
        cv2.putText(image, f"Gesture: {display_text}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(image, f"Ducking: {ducking}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Dino Game Control", image)

        if cv2.waitKey(10) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()