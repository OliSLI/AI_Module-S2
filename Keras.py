#imports supporting modules
import time
from pathlib import Path
from urllib.request import urlopen
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import tensorflow_datasets as tfds
import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
#sets frame rate
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)

#loads class names and model
class_names = ["rock", "paper", "scissors"]
classifier = keras.models.load_model("rps_cnn.keras")
#defines path in CPU memory and creates directory if not found
model_path = Path.home() / ".cache" / "s2-ai" / "hand_landmarker.task"
model_path.parent.mkdir(parents=True, exist_ok=True)
#downloads model if not found in CPU memory
#https://pierre-schwartz.medium.com/real-time-hand-tracking-in-python-with-opencv-and-mediapipe-5e132dbba7fa
if not model_path.exists():
    model_url = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )
    with urlopen(model_url, timeout=30) as response:
        model_path.write_bytes(response.read())
#defines options for mediapipelines hand tracker model, path, running mode and max hands to track
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)
#mediapipe hand tracker model used to detect hands in video stream
with mp.tasks.vision.HandLandmarker.create_from_options(options) as hand_landmarker:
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

            result = hand_landmarker.detect_for_video(
                #converts frame into mediapipe format and generates timestamp
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                time.monotonic_ns() // 1_000_000,
            )
            #https://pierre-schwartz.medium.com/real-time-hand-tracking-in-python-with-opencv-and-mediapipe-5e132dbba7fa
            #helps crop hand from frame into 96x96 image for model to predict from
            for landmarks in result.hand_landmarks:
                #boundaries for hands
                xs = [p.x for p in landmarks]
                ys = [p.y for p in landmarks]
                #adds padding for box to ensure hand is fully selected, no cropping
                pad_x = max(8, int((max(xs) - min(xs)) * w * 0.15))
                pad_y = max(8, int((max(ys) - min(ys)) * h * 0.15))
                left = max(0, int(min(xs) * w) - pad_x)
                top = max(0, int(min(ys) * h) - pad_y)
                right = min(w - 1, int(max(xs) * w) + pad_x)
                bottom = min(h - 1, int(max(ys) * h) + pad_y)

                #crops the hand from frame and resizes to 96x96
                crop = rgb[top:bottom, left:right]
                if crop.size == 0:
                    continue
                crop = cv2.resize(crop, (96, 96)).astype("float32")  
                #calculates probability using the model and gives label of greatest probability
                probs = classifier.predict(crop[np.newaxis], verbose=0)[0]
                label = f"{class_names[probs.argmax()]} {probs.max():.2f}"
                #gives prediction label
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, label, (left, max(20, top - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            #makes window with feed
            cv2.imshow("Rock Paper Scissors", frame)
            #quits the program if user presses q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()