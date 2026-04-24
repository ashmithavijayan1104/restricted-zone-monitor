import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(layout="wide")
st.title(" Restricted Zone Safety Monitor")

# ---------------- INIT ----------------
model = YOLO("yolov8n.pt")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

ZONE_TOP_LEFT = (200, 150)
ZONE_BOTTOM_RIGHT = (440, 380)

run = st.toggle("Start System")

# UI placeholders
col1, col2 = st.columns([3, 1])
frame_placeholder = col1.empty()

status_box = col2.empty()

# ---------------- FUNCTIONS ----------------
def detect_gesture(frame, hands):
    gesture = "NONE"
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    if res.multi_hand_landmarks:
        for hand in res.multi_hand_landmarks:
            lm = hand.landmark

            if lm[8].y < lm[6].y:
                gesture = "PALM"
            else:
                gesture = "FIST"

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    return gesture, frame

# ---------------- MAIN ----------------
if run:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:

        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                st.error("Camera not working")
                break

            frame = cv2.resize(frame, (480,360))
            overlay = frame.copy()

            # -------- YOLO TRACKING --------
            results = model.track(frame, persist=True)

            active_ids = set()
            alert = "SAFE"

            for r in results:
                for box in r.boxes:

                    if int(box.cls[0]) != 0:
                        continue

                    if box.id is None:
                        continue

                    track_id = int(box.id[0])
                    active_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1+x2)//2, (y1+y2)//2

                    if (ZONE_TOP_LEFT[0] < cx < ZONE_BOTTOM_RIGHT[0] and
                        ZONE_TOP_LEFT[1] < cy < ZONE_BOTTOM_RIGHT[1]):
                        color = (0,0,255)
                        alert = "DANGER"
                    else:
                        color = (0,255,0)

                    cv2.rectangle(overlay, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(overlay, f"ID {track_id}", (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # -------- GESTURE --------
            gesture, overlay = detect_gesture(overlay, hands)

            # -------- CONTROL --------
            system_state = "ACTIVE"

            if gesture == "PALM":
                system_state = "PAUSED"
            elif gesture == "FIST":
                system_state = "ACTIVE"

            # -------- DRAW ZONE --------
            cv2.rectangle(overlay, ZONE_TOP_LEFT, ZONE_BOTTOM_RIGHT, (255,0,0), 2)

            # -------- UI OVERLAY --------
            cv2.rectangle(overlay, (0,0), (640,120), (30,30,30), -1)

            cv2.putText(overlay, f"STATE: {system_state}", (20,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(overlay, f"PEOPLE: {len(active_ids)}", (20,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(overlay, f"ALERT: {alert}", (20,90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0,255,0) if alert=="SAFE" else (0,0,255), 2)

            # -------- ALERT EFFECT --------
            if alert == "DANGER":
                red = overlay.copy()
                cv2.rectangle(red, (0,0), (640,480), (0,0,255), -1)
                overlay = cv2.addWeighted(red, 0.2, overlay, 0.8, 0)

            # -------- DISPLAY --------
            frame_placeholder.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

            # -------- SIDE PANEL --------
            status_box.markdown(f"""
            ### 📊 System Status
            - **State:** {system_state}
            - **People:** {len(active_ids)}
            - **Alert:** {alert}
            - **Gesture:** {gesture}
            """)

            time.sleep(0.03)

    cap.release()