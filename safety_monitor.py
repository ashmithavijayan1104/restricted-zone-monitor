import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque, defaultdict

# ---------------- INIT ----------------
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

frame_w, frame_h = 640, 480

# Buffers
presence_buffer = deque(maxlen=5)
activity_buffer = deque(maxlen=10)

# Temporal tracking
track_history = defaultdict(int)  # how many frames object persists
prev_centers = []

# ---------------- FUNCTIONS ----------------
def get_center(x1, y1, x2, y2):
    return int((x1+x2)//2), int((y1+y2)//2)

def classify_presence(count):
    if count == 0:
        return "NO HUMAN"
    elif count == 1:
        return "SINGLE"
    else:
        return "MULTIPLE"

def classify_distance(box_height):
    if box_height > 300:
        return "DANGER"
    elif box_height > 180:
        return "WARNING"
    else:
        return "SAFE"

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (frame_w, frame_h))
    results = model(frame)

    valid_centers = []
    safety_state = "SAFE"

    # -------- DETECTION + FILTERING --------
    for r in results:
        for box in r.boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls != 0:
                continue

            # 🔴 Confidence filter
            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1

            # 🔴 Size filter
            if w < 50 or h < 100:
                continue

            # 🔴 Aspect ratio filter
            if h / w < 1.2:
                continue

            cx, cy = get_center(x1, y1, x2, y2)

            valid_centers.append((cx, cy))

            # Safety estimation
            safety_state = classify_distance(h)

            color = (0,255,0) if safety_state=="SAFE" else (0,255,255) if safety_state=="WARNING" else (0,0,255)

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

    # -------- TEMPORAL VALIDATION --------
    stable_centers = []
    for c in valid_centers:
        track_history[c] += 1

        # Only accept if seen for ≥ 3 frames
        if track_history[c] >= 3:
            stable_centers.append(c)

    # Clean old tracks
    keys = list(track_history.keys())
    for k in keys:
        if k not in valid_centers:
            track_history[k] = 0

    person_count = len(stable_centers)

    # -------- PRESENCE --------
    presence_buffer.append(person_count)
    stable_count = max(set(presence_buffer), key=presence_buffer.count)
    presence = classify_presence(stable_count)

    # -------- ACTIVITY --------
    movement = 0
    for i, c in enumerate(stable_centers):
        if i < len(prev_centers):
            px, py = prev_centers[i]
            movement += abs(c[0]-px) + abs(c[1]-py)

    activity_buffer.append(movement)
    avg_move = sum(activity_buffer)/len(activity_buffer)

    if avg_move < 50:
        activity = "LOW"
    elif avg_move < 150:
        activity = "MEDIUM"
    else:
        activity = "HIGH"

    prev_centers = stable_centers

    # -------- UI PANEL --------
    overlay = frame.copy()

    cv2.rectangle(overlay, (0,0), (640,120), (30,30,30), -1)

    cv2.putText(overlay, f"PRESENCE: {presence}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(overlay, f"SAFETY: {safety_state}", (20,75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0,255,0) if safety_state=="SAFE" else (0,255,255) if safety_state=="WARNING" else (0,0,255), 2)

    cv2.putText(overlay, f"ACTIVITY: {activity}", (20,110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Robotics Safety Monitor", overlay)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()