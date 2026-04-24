#  Restricted Zone Safety Monitor

A real-time computer vision system that detects human presence, monitors restricted zones, and triggers safety alerts using deep learning.

---

##  Features

-  Human detection using YOLOv8  
-  Multi-object tracking (no duplicate counting)  
-  Restricted zone monitoring  
-  Real-time safety alerts  
-  Gesture-based control (pause/resume)  
-  Streamlit dashboard UI  

---

##🧠 Tech Stack

- Python  
- OpenCV  
- YOLOv8 (Ultralytics)  
- MediaPipe  
- Streamlit  

---

## How It Works

1. Camera captures live video  
2. YOLO detects and tracks people  
3. System checks if a person enters restricted zone  
4. Alert is triggered if violation occurs  
5. Gesture control allows system interaction  
6. Results are displayed on a live dashboard  

---

##▶️ Run Locally

```bash
streamlit run app.py