import mediapipe as mp
import numpy as np
import os

from helpers import get_letter

# The code to set up the mediapipe landmarker tool was taken directly from their website.
# I intend to look through it more carefully, but for the purpose of this project, it works.
# The focus of this project is on the PCA and its applications, not on how tools are implemented,
# but it's still just a good skill to learn, and that I intend to practice.

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
)

detector = HandLandmarker.create_from_options(options)

# identifying where all the training + testing images are
training_path = "alphabet_train"
testing_path = "alphabet_test"
hand_train_data = []
hand_test_data = []

# test labels are numbers 1-26
# 1 is a, 2 is b, etc.
hand_train_labels = [get_letter(file) for file in os.listdir(training_path)]
hand_test_labels = [get_letter(file) for file in os.listdir(testing_path)]

# identifying the hand position in each photo and appending it as a single vector to the training data list
for file in os.listdir(training_path):
    path = os.path.join(training_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    hand_train_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])

# doing the same for all testing data
for file in os.listdir(testing_path):
    path = os.path.join(testing_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    hand_test_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])

# transposing the lists and turning them into arrays so we can do pca on them
hand_train_data = np.transpose(np.array(hand_train_data))
hand_test_data = np.transpose(np.array(hand_test_data))
print(hand_train_data.shape)
print(hand_test_data.shape)

"""

todo:
- calculate the covariance matrix of the training data
- calculate the eigenvectors of the covariance matrix
- project the mean centered training data onto the first n eigenvectors
- project the mean centered (from the mean of the training data) testing data onto the first n eigenvectors
- calculate the distances from every 

"""