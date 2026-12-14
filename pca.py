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
hand_train_labels = [file.lower()[0] for file in os.listdir(training_path)]
hand_test_labels = [file.lower()[0] for file in os.listdir(testing_path)]

# identifying the hand position in each photo and appending it as a single vector to the training data list
for index, file in enumerate(os.listdir(training_path)):
    path = os.path.join(training_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    try:
        hand_train_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])
    except IndexError:
        print("no hand detected: " + file + " removing from list")
        hand_train_labels.pop(index)


# doing the same for all testing data
for index, file in enumerate(os.listdir(testing_path)):
    path = os.path.join(testing_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    try:
        hand_test_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])
    except IndexError:
        print("no hand detected: " + file + " removing from list")
        hand_test_labels[index] = "null"

# there's a better way to do this but i can figure it out later
hand_test_labels = [label for label in hand_test_labels if label != "null"]

# transposing the lists and turning them into arrays so we can do pca on them
hand_train_data = np.transpose(np.array(hand_train_data))
hand_test_data = np.transpose(np.array(hand_test_data))


# we want a covariance matrix of size 42x42, which is the covariance between every data point in the hand
cov_matrix = np.cov(np.transpose(hand_train_data), rowvar=False)

# calculating the eigenvectors
# python cannot automatically only give us the first n eigenvectors like matlab does
# so we have to do that ourselves
accuracies = []

num_eigen = 20
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
top_eigenvalues = eigenvalues[::-1][:num_eigen]
top_eigenvectors = eigenvectors[::-1][:num_eigen]

# projecting mean centered data onto the eigenvectors
centered_training_hands = hand_train_data - np.mean(hand_train_data, axis=1)[:, None]
projected_training_faces = np.linalg.lstsq(top_eigenvectors.T, centered_training_hands, rcond=None)[0]

centered_testing_hands = hand_test_data - np.mean(hand_train_data, axis=1)[:, None]
projected_testing_faces = np.linalg.lstsq(top_eigenvectors.T, centered_testing_hands, rcond=None)[0]

# calculating the distances from every test hand projection to every training hand projection
# every row is a training hand
# every column is a testing hand
distances = []
for i in range(np.size(projected_training_faces, axis=1)):
    distances.append([])
    for j in range(np.size(projected_testing_faces, axis=1)):
        distances[i].append(float(np.linalg.norm(projected_training_faces[:, i] - projected_testing_faces[:, j])))

distances = np.array(distances)

# calculating the minimum in each column gets us the closest match
guesses = [hand_train_labels[i] for i in np.argmin(distances, axis=0)] 
print("guesses: " + str(guesses))
print("actual letters: " + str(hand_test_labels))

# calculating accuracy
matches = [a == b for a, b in zip(guesses, hand_test_labels)]
accuracy = sum(matches) / len(matches)
print("accuracy: " + str(accuracy))