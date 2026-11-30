#This code is based on the TensorFlow tutorial: https://www.tensorflow.org/tutorials/images/classification

import os
import random
import numpy as np                  # Number handling library
import matplotlib.pyplot as plt     # For graph
import tensorflow as tf              # Machinelearning library
import tensorflow_datasets as tfds   # Loads rock paper scissors dataset
from tensorflow import keras         # loads keras for building neural model
from sklearn.model_selection import train_test_split  # Splits data into training /validation sets
from sklearn.metrics import classification_report, ConfusionMatrixDisplay  # For model performance viewing

from sklearn.dummy import DummyClassifier #used for baseline model to compare with CNN performance
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
SEED = 22

#Sets the seed for reproducibility, ensuring results are consistent
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()



IMG = 96 #resizes images to 96x96. quicker/less intense

#downloads and prepares the dataset, asignes images their labels and information about the categories so the model can learn to recognise the signs.
(train_raw, test_raw), info = tfds.load(
    "rock_paper_scissors", split=["train", "test"], as_supervised=True, with_info=True, shuffle_files=False)
class_names = info.features["label"].names

#takes the dataset and converts the contents into numpy arrays, ready for the model
def to_arrays(ds):
    xs, ys = [], []
    for x, y in ds:
        xs.append(tf.image.resize(x, (IMG, IMG)).numpy().round().astype("uint8"))
        ys.append(int(y))
    return np.stack(xs), np.array(ys)

#training dataset into NumPy arrays
X, y = to_arrays(train_raw)
X_test, y_test = to_arrays(test_raw)
# Splits 87% training, 13% validation
# stratify=y ensures that each class is represented proportionally
# random_state=42 ensures the split is reproducible
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.13,
    stratify=y,
    random_state=22
)

#gives baseline performance of an untrained model, can be used in comparison to CNN later
X_tr = np.zeros((len(y_train), 1))
X_te = np.zeros((len(y_test), 1))

dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_train)
pred = dummy.predict(X_te)

print("test accuracy :", accuracy_score(y_test, pred))
print("test precision:", precision_score(y_test, pred, average="macro", zero_division=0))
print("test recall   :", recall_score(y_test, pred, average="macro"))
print("test F1       :", f1_score(y_test, pred, average="macro", zero_division=0))

print("cv accuracy   :", cross_val_score(dummy, X_tr, y_train, cv=5, scoring="accuracy").mean())
print("cv recall     :", cross_val_score(dummy, X_tr, y_train, cv=5, scoring="recall_macro").mean())

# setup for cnn
model = keras.models.Sequential([

    #input, 96x96 rgb
    keras.Input(shape=[IMG, IMG, 3]),

    #changes values 0-255 to 0-1, e.g. 255 becomes 1, 128 becomes 0.5
    keras.layers.Rescaling(1 / 255.),

    # First convolutional layer, 2D extracts features from image
    # 32 filters, 3x3 kernal size, same padding so dimensions remain 96x96, 
    # ReLU activation introduces non-linearity
    # padding="same" keeps the output dimensions unchanged
    # relu sets negative values to zero, allowing learning of complex patterns
    keras.layers.Conv2D(
        32, 3, padding="same", activation="relu"
    ),
    # reduces dimentions of map, max value in the 2x2 window
    keras.layers.MaxPooling2D(2),

    # Second convolutional layer
    # 64 filters instead of 32
    keras.layers.Conv2D(
        64, 3, padding="same", activation="relu"
    ),

    keras.layers.MaxPooling2D(2),
    # Goes 2D to 1D, from map to vector array
    keras.layers.Flatten(),

    # 128 neurons
    # adjusts the weights of the inputs to increase accuracy of classification
    keras.layers.Dense(128, activation="relu"),
    # dropout randomly disables 50% of neurons during training, stops dependency on certain neurons, less overfitting
    keras.layers.Dropout(0.5),


    # output
    # 3 output neurons for 3 classes, softmax converts outputs into class probabilities
    keras.layers.Dense(len(class_names), activation="softmax"),
])


# configures the model before training
model.compile(
    # calculates the difference between true and predicted labels, used to update model weights
    loss="sparse_categorical_crossentropy",
    # adam updates the weights and biases of the CNN using a calculated gradient
    optimizer="adam",
    # posts accuracy of each epoch to terminal
    metrics=["accuracy"]
)


# cnn training 
model.fit(
    X_train,
    y_train,
    # 10 cycles
    epochs=10,
    # calcs performance on validation dataset after each epoch
    validation_data=(X_val, y_val)
)


# use the trained model to predict the classes of test dataset
pred = model.predict(X_test).argmax(axis=1)


# classification report to evaluate model performance
# This displays precision, recall, F1-score and support for each class
# target_names provides readable class names instead of numerical labels
print(
    classification_report(
        y_test,
        pred,
        target_names=class_names
    )
)
# saves cnn model 
print("REACHED MODEL SAVE", flush=True)
save_path = os.path.join(os.getcwd(), "rps_cnn.keras")
model.save(save_path)

# prints path location
print("Full path:", save_path, flush=True)

# confusionmatrix the actual labels (y_test) with predicted labels (pred)
ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred,
    display_labels=class_names,
    cmap="Blues"
)


# saves the confusion matrix
# dpi = image res 
# bbox_inches="tight" sorts out fit
plt.savefig(
    "confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)


# opens confusion matrix window
plt.show()