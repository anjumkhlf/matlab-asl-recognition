import mediapipe as mp
import numpy as np
import os

# Setting up the hand detector
# For transparency purposes, this is sample code from the Mediapipe website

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

# Identifying the paths with training images/initiializing lists for later
training_path = "alphabet_train"
testing_path = "alphabet_test"
hand_train_data = []
hand_test_data = []

# Assigning labels to each image
# Because each image starts with the letter it represents, we can use tthe file name
# to assign each file its letter
hand_train_labels = [file.lower()[0] for file in os.listdir(training_path)]
hand_test_labels = [file.lower()[0] for file in os.listdir(testing_path)]

# Identifying the hand position in each photo and appending it as a single vector to the training data list
# We recieve the hand data as lists of X, Y, Z coordinates, we ignore Z and append X and Y into a single vector
for index, file in enumerate(os.listdir(training_path)):
    path = os.path.join(training_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    try: # Sometimes a hand just isn't detected in the data, so we need to catch the error if it happens
        hand_train_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])
    except IndexError:
        print("no hand detected: " + file + " removing from list")
        hand_train_labels.pop(index)


# Same as above, but for the testing data
for index, file in enumerate(os.listdir(testing_path)):
    path = os.path.join(testing_path, file)
    mp_image = mp.Image.create_from_file(path)
    result = detector.detect(mp_image)
    try:
        hand_test_data.append([hand.x for hand in result.hand_world_landmarks[0]] + [hand.y for hand in result.hand_world_landmarks[0]])
    except IndexError:
        print("no hand detected: " + file + " removing from list")
        hand_test_labels[index] = "null"

# This is how I decided to get rid of all the images that can't be recognized
# There's probably a better way to do this but this works so it isn't stupid
hand_test_labels = [label for label in hand_test_labels if label != "null"]

# Transposing the lists and turning them into arrays so we can do PCA on them
# Each row is a data point in the hand (feature)
# Each column is a different hand (observation)
hand_train_data = np.transpose(np.array(hand_train_data))
hand_test_data = np.transpose(np.array(hand_test_data))
print(hand_train_data.shape)

# We want a covariance matrix of size 42x42, which is the covariance between every data point in the hand
cov_matrix = np.cov(np.transpose(hand_train_data), rowvar=False)

# Calculating the eigenvectors
# Python cannot automatically only give us the n eigenvectors that correspond to the 
# n largest eigenvalues like MATLAB does, so we have to do that part ourselves
num_eigen = 20
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
top_eigenvalues = eigenvalues[::-1][:num_eigen]
top_eigenvectors = eigenvectors[::-1][:num_eigen]

# Mean centering the training data and projecting it onto the eigenvectors
centered_training_hands = hand_train_data - np.mean(hand_train_data, axis=1)[:, None]
projected_training_faces = np.linalg.lstsq(top_eigenvectors.T, centered_training_hands, rcond=None)[0]

# Mean centering the testing data (using the training data mean) and projecting it onto the eigenvectors
centered_testing_hands = hand_test_data - np.mean(hand_train_data, axis=1)[:, None]
projected_testing_faces = np.linalg.lstsq(top_eigenvectors.T, centered_testing_hands, rcond=None)[0]

# Calculating the distances from every test hand projection to every training hand projection
# Every row corresponds to a training hand, every column corresponds to a testing hand
distances = []
for i in range(np.size(projected_training_faces, axis=1)):
    distances.append([])
    for j in range(np.size(projected_testing_faces, axis=1)):
        distances[i].append(float(np.linalg.norm(projected_training_faces[:, i] - projected_testing_faces[:, j])))

distances = np.array(distances)

# Calculating the minimum value in each column gives us the closest guess
guesses = [hand_train_labels[i] for i in np.argmin(distances, axis=0)] 
print("guesses: " + str(guesses))
print("actual letters: " + str(hand_test_labels))

# Calculating accuracy
matches = [a == b for a, b in zip(guesses, hand_test_labels)]
accuracy = sum(matches) / len(matches)
print("accuracy: " + str(accuracy))