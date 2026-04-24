import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from collections import deque

# ---------------- INIT ----------------
model = YOLO("yolov8n.pt")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Tracking
centers = {}
person_id = 0
entered = 0
exited = 0
line_y = 250

# Stability
count_buffer = deque(maxlen=5)
stable_inside = 0

# Heatmap
heatmap = np.zeros((480, 640), dtype=np.float32)

# Gesture state
system_state = "RUNNING"
gesture_text = ""
frame_count = 0

# ---------------- FUNCTIONS ----------------
def get_center(x1, y1, x2, y2):
    return int((x1 + x2)//2), int((y1 + y2)//2)

# ---------------- MAIN ----------------
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        frame_count += 1

        # -------- HAND DETECTION (every frame) --------
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_hands = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        gesture_text = ""

        if results_hands.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results_hands.multi_hand_landmarks):

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                lm = hand_landmarks.landmark
                fingers = []

                # Thumb (basic logic)
                if lm[4].x < lm[3].x:
                    fingers.append("THUMB")

                if lm[8].y < lm[6].y:
                    fingers.append("INDEX")
                if lm[12].y < lm[10].y:
                    fingers.append("MIDDLE")
                if lm[16].y < lm[14].y:
                    fingers.append("RING")
                if lm[20].y < lm[18].y:
                    fingers.append("PINKY")

                count = len(fingers)

                if count == 0:
                    gesture_text = "FIST"
                elif count == 5:
                    gesture_text = "PALM"
                elif "INDEX" in fingers:
                    gesture_text = "INDEX"

        # -------- GESTURE CONTROL --------
        if gesture_text == "PALM":
            system_state = "RUNNING"
        elif gesture_text == "FIST":
            system_state = "PAUSED"
        elif gesture_text == "INDEX":
            heatmap[:] = 0  # reset heatmap

        # -------- YOLO (every 3 frames) --------
        new_centers = {}

        if frame_count % 3 == 0 and system_state == "RUNNING":
            results = model(frame)

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])

                    if cls == 0:  # person
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx, cy = get_center(x1, y1, x2, y2)

                        # Heatmap update
                        heatmap[cy, cx] += 1

                        matched_id = None

                        for pid, (px, py) in centers.items():
                            if abs(cx - px) < 50 and abs(cy - py) < 50:
                                matched_id = pid
                                break

                        if matched_id is None:
                            person_id += 1
                            matched_id = person_id

                        new_centers[matched_id] = (cx, cy)

                        # Draw box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                        cv2.putText(frame, f"ID {matched_id}", (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

                        # Entry/Exit
                        if matched_id in centers:
                            prev_y = centers[matched_id][1]

                            if prev_y < line_y and cy >= line_y:
                                entered += 1
                            elif prev_y > line_y and cy <= line_y:
                                exited += 1

            centers = new_centers

        # -------- STABILITY --------
        inside = entered - exited
        count_buffer.append(inside)

        if len(count_buffer) == 5:
            stable_inside = max(set(count_buffer), key=count_buffer.count)
        else:
            stable_inside = inside

        # -------- HEATMAP --------
        heatmap_blur = cv2.GaussianBlur(heatmap, (25,25), 0)
        heatmap_norm = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = cv2.applyColorMap(heatmap_norm.astype('uint8'), cv2.COLORMAP_JET)

        overlay = cv2.addWeighted(frame, 0.7, heatmap_color, 0.3, 0)

        # -------- UI --------
        cv2.line(overlay, (0, line_y), (640, line_y), (255,0,0), 2)

        cv2.putText(overlay, f"State: {system_state}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(overlay, f"Gesture: {gesture_text}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(overlay, f"Entered: {entered}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.putText(overlay, f"Exited: {exited}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        cv2.putText(overlay, f"Inside: {stable_inside}", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

        cv2.imshow("Multimodal System", overlay)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()