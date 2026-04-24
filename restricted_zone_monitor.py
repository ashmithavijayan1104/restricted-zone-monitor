import cv2
import time
import csv
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from collections import deque

# ---------------- INIT ----------------
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

frame_w, frame_h = 640, 480

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# -------- Restricted Zone (rectangle) --------
# You can tweak this based on your camera
ZONE_TOP_LEFT = (200, 150)
ZONE_BOTTOM_RIGHT = (440, 380)

# -------- Buffers --------
presence_buffer = deque(maxlen=5)
event_cooldown = 0

# -------- Logging --------
log_file = "events_log.csv"
with open(log_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "Event", "TrackID"])

# -------- State --------
system_state = "ACTIVE"   # ACTIVE / PAUSED
last_alert = "NONE"

# ---------------- FUNCTIONS ----------------
def classify_presence(count):
    if count == 0:
        return "NO HUMAN"
    elif count == 1:
        return "SINGLE"
    else:
        return "MULTIPLE"

def in_zone(cx, cy):
    return (ZONE_TOP_LEFT[0] < cx < ZONE_BOTTOM_RIGHT[0] and
            ZONE_TOP_LEFT[1] < cy < ZONE_BOTTOM_RIGHT[1])

def log_event(event, tid):
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([time.strftime("%H:%M:%S"), event, tid])

# ---------------- MAIN ----------------
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (frame_w, frame_h))
        overlay = frame.copy()

        # -------- TRACKING --------
        results = model.track(frame, persist=True)

        active_ids = set()
        zone_violation_ids = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls != 0:
                    continue

                if box.id is None:
                    continue

                track_id = int(box.id[0])
                active_ids.add(track_id)

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2)//2, (y1 + y2)//2

                # Check zone violation
                if in_zone(cx, cy):
                    zone_violation_ids.append(track_id)
                    color = (0, 0, 255)  # RED = danger
                else:
                    color = (0, 255, 0)

                cv2.rectangle(overlay, (x1,y1), (x2,y2), color, 2)
                cv2.circle(overlay, (cx, cy), 4, color, -1)
                cv2.putText(overlay, f"ID {track_id}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # -------- PRESENCE --------
        presence_buffer.append(len(active_ids))
        stable_count = max(set(presence_buffer), key=presence_buffer.count)
        presence = classify_presence(stable_count)

        # -------- GESTURE --------
        gesture = "NONE"
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_hands = hands.process(image_rgb)

        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                lm = hand_landmarks.landmark
                fingers = []

                if lm[8].y < lm[6].y:
                    fingers.append(1)
                if lm[12].y < lm[10].y:
                    fingers.append(1)

                count = len(fingers)

                if count == 0:
                    gesture = "FIST"
                elif count >= 2:
                    gesture = "PALM"

                mp_draw.draw_landmarks(overlay, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # -------- SYSTEM CONTROL --------
        if gesture == "PALM":
            system_state = "PAUSED"
        elif gesture == "FIST":
            system_state = "ACTIVE"

        # -------- ALERT LOGIC --------
        alert = "SAFE"

        if system_state == "ACTIVE":
            if len(zone_violation_ids) > 0:
                alert = "DANGER"
                if event_cooldown == 0:
                    for tid in zone_violation_ids:
                        log_event("ZONE VIOLATION", tid)
                    event_cooldown = 20
            else:
                alert = "SAFE"

        else:
            alert = "PAUSED"

        if event_cooldown > 0:
            event_cooldown -= 1

        # -------- DRAW ZONE --------
        cv2.rectangle(overlay, ZONE_TOP_LEFT, ZONE_BOTTOM_RIGHT,
                      (255,0,0), 2)

        # -------- UI PANEL --------
        cv2.rectangle(overlay, (0,0), (640,140), (30,30,30), -1)

        cv2.putText(overlay, f"STATE: {system_state}", (20,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(overlay, f"PRESENCE: {presence}", (20,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(overlay, f"ALERT: {alert}", (20,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0,255,0) if alert=="SAFE" else (0,0,255), 2)

        cv2.putText(overlay, f"GESTURE: {gesture}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # -------- ALERT OVERLAY --------
        if alert == "DANGER":
            red_overlay = overlay.copy()
            cv2.rectangle(red_overlay, (0,0), (640,480), (0,0,255), -1)
            overlay = cv2.addWeighted(red_overlay, 0.2, overlay, 0.8, 0)

        cv2.imshow("Restricted Zone Safety Monitor", overlay)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()