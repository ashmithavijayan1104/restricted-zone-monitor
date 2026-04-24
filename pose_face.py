import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        h, w, _ = image.shape

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                # Draw mesh
                mp_draw.draw_landmarks(
                    image,
                    face_landmarks,
                    mp_face.FACEMESH_CONTOURS
                )

                lm = face_landmarks.landmark

                # -------- KEY FEATURES --------
                features = {
                    "NOSE": lm[1],
                    "CHIN": lm[152],
                    "LEFT EYE": lm[33],
                    "RIGHT EYE": lm[263],
                    "LEFT BROW": lm[70],
                    "RIGHT BROW": lm[300],
                    "LIPS": lm[13],
                    "LEFT EAR": lm[234],
                    "RIGHT EAR": lm[454]
                }

                # Convert normalized to pixel
                def to_pixel(point):
                    return int(point.x * w), int(point.y * h)

                # Draw points + labels
                for name, point in features.items():
                    x, y = to_pixel(point)

                    # Draw point
                    cv2.circle(image, (x, y), 3, (0, 255, 0), -1)

                    # White outline (background effect)
                    cv2.putText(
                        image,
                        name,
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        3
                    )

                    # Black bold text
                    cv2.putText(
                        image,
                        name,
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1
                    )

        cv2.imshow("Face Feature Detection", image)

        if cv2.waitKey(10) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()