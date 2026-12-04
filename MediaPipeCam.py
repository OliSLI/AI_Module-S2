import time
from pathlib import Path
from urllib.request import urlopen
import cv2
import joblib
import mediapipe as mp
import numpy as np
#gets class names and loads trained Random Forest classifier from file
class_names = ["rock", "paper", "scissors"]
clf = joblib.load("rps_landmarks.joblib")
#defines path in CPU memory and creates directory if not found
model_path = Path.home() / ".cache" / "s2-ai" / "hand_landmarker.task"
model_path.parent.mkdir(parents=True, exist_ok=True)
#downloads model if not found in CPU memory
if not model_path.exists():
    url = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
           "hand_landmarker/float16/1/hand_landmarker.task")
    with urlopen(url, timeout=30) as r:
        model_path.write_bytes(r.read())
#defines options for mediapipelines hand tracker model, path, running mode and max hands to track
#https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python used for code information and guidance on how to install and use mediapipe hand tracker 
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)
#mediapipe hand tracker model used to detect hands in video stream
with mp.tasks.vision.HandLandmarker.create_from_options(options) as hand_landmarker:
    cap = cv2.VideoCapture(0)
    try:
        #error handling
        if not cap.isOpened():
            raise RuntimeError("Error: Could not open video source.")
        #while keeps camera running until user presses q to quit
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            #converts frame to RGB and gets height and width of frame
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            #converts frame into mediapipe format and generates timestamp
            result = hand_landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                time.monotonic_ns() // 1_000_000,
            )
            #Loops for each hand detected by MediaPipe.
            #New method to calcualtate bounding box and label for each hand detected as had issue with previous method in keras.py
            for landmarks in result.hand_landmarks:
                #Extracts xyz coordinates of the hand landmarks.
                pts = np.array([[p.x, p.y, p.z] for p in landmarks])
                #Normalises cords relative to the wrist.
                feats = pts - pts[0]
                #scales and flattens into 1d vector 
                feats = (feats / np.abs(feats).max()).flatten()
                #uses model to predict probabilities for each class
                probs = clf.predict_proba(feats[np.newaxis])[0]
                #selects the class with highest prob and formates label with name and prob
                label = f"{class_names[probs.argmax()]} {probs.max():.2f}"

                #calcs the bounding box coordinates for hand
                left, top = int(pts[:, 0].min() * w) - 10, int(pts[:, 1].min() * h) - 10
                right, bottom = int(pts[:, 0].max() * w) + 10, int(pts[:, 1].max() * h) + 10
                #makes green box around hand then adds metadata
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, label, (left, max(20, top - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            #makes window to display stream and wait for quit using q input
            cv2.imshow("Rock Paper Scissors (landmarks)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()