from pathlib import Path
from urllib.request import urlopen
import joblib
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import tensorflow_datasets as tfds
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import os
import random


#set seed for reproducibility
SEED = 22
#https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python used for code information and guidance on how to install and use mediapipe hand tracker 
random.seed(SEED)
np.random.seed(SEED)
#defines path in CPU memory and creates directory if not found
model_path = Path.home() / ".cache" / "s2-ai" / "hand_landmarker.task"
model_path.parent.mkdir(parents=True, exist_ok=True)
#downloads model if not found in CPU memory
if not model_path.exists():
    url = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
           "hand_landmarker/float16/1/hand_landmarker.task")
    with urlopen(url, timeout=30) as r:
        model_path.write_bytes(r.read())
#initializes mediapipe hand tracker model used to detect hands from dataset images
detector = mp.tasks.vision.HandLandmarker.create_from_options(
    #defines options for mediapipelines hand tracker model, path, running mode and max hands to track
    mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1
    )
)

#function to detect a hand and extract landmark coordinates.
def landmark_features(rgb_image):
    #uses MediaPipe to detect the hand in RGB image
    result = detector.detect(mp.Image(
        image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image)))
    #returns none if no hand is detected.
    if not result.hand_landmarks:
        return None
    #extracts the xyz coordinates of the hand landmarks.
    pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]])
    pts -= pts[0]

    # scales the coordinates to a range of -1 to 1, and flattens the array into a 1D vector.
    return (pts / np.abs(pts).max()).flatten()

#function to extract hand landmark features and labels from a dataset
#https://www.tensorflow.org/datasets/api_docs/python/tfds/as_numpy 
def extract(ds):
    #creates empty lists to store the features (X) and labels (y) and counter for images processed
    X, y, total = [], [], 0
    for img, label in tfds.as_numpy(ds):
        total += 1
        f = landmark_features(img)
        if f is not None:
            X.append(f)
            y.append(label)
    print(f"hands detected: {len(X)}/{total}")
    return np.array(X), np.array(y)

#splits dataset into testing and training. extracts landmark features and labels using extract function
(train_raw, test_raw), info = tfds.load(
    "rock_paper_scissors", split=["train", "test"], as_supervised=True, with_info=True,shuffle_files=False)
class_names = info.features["label"].names
X_train, y_train = extract(train_raw)
X_test, y_test = extract(test_raw)

# creates a Random Forest classifier using 200 decision trees.
#https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
clf.fit(X_train, y_train)

# trains the classifier using the training features and labels.
pred = clf.predict(X_test)

print(classification_report(y_test, pred, target_names=class_names))

# saves the confusion matrix in repo
#https://joblib.readthedocs.io/](https://joblib.readthedocs.io 
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=class_names, cmap="Blues")
plt.savefig("confusion_matrix_landmarks.png", dpi=150, bbox_inches="tight")
plt.show()
#saves the trained model to repo
joblib.dump(clf, "rps_landmarks.joblib")