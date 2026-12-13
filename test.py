import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import numpy as np

# Read the model file into a byte buffer
with open("hand_landmarker.task", "rb") as f:
    model_data = f.read()

# Pass the buffer instead of the path
base_options = python.BaseOptions(model_asset_buffer=model_data)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

mp_image = mp.Image.create_from_file("hand4.jpg")
result = detector.detect(mp_image)

"""
for i, hand_landmarks in enumerate(result.hand_landmarks):
    wrist = hand_landmarks[i]
    print(f"{wrist.x:.2f} {wrist.y:.2f}")

"""

print("x results:")
for i in range(21):
    print( round( result.hand_landmarks[0][i].x , 2))

print("y results:")
for i in range(21):
    print( round( result.hand_landmarks[0][i].y , 2))
