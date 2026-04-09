import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import numpy as np
import joblib
import pandas as pd
import torch, pickle
import torch.nn as nn

class HandMLP(nn.Module):
    def __init__(self, input_size=63, num_classes=26):
        super(HandMLP, self).__init__()
        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Layer 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Layer 3
            nn.Linear(64, 32),
            nn.ReLU(),
            
            # Output
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

model = HandMLP(input_size=63, num_classes=26)

# Load everything back in
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Re-initialize the model architecture and load weights
model = HandMLP(input_size=63, num_classes=26)
model.load_state_dict(torch.load('hand_model.pth'))
model.eval()

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO, # Specifically for video sequences
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    mp_drawing.draw_landmarks(
      annotated_image,
      hand_landmarks,
      mp_hands.HAND_CONNECTIONS,
      mp_drawing_styles.get_default_hand_landmarks_style(),
      mp_drawing_styles.get_default_hand_connections_style())

    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks]
    y_coordinates = [landmark.y for landmark in hand_landmarks]
    text_x = int(min(x_coordinates) * width)
    text_y = int(min(y_coordinates) * height) - MARGIN

    # Draw handedness (left or right hand) on the image.
    cv2.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

  return annotated_image

# model_dict = joblib.load('asl_model.p')
# model = model_dict['model']
# label_encoder = joblib.load('label_encoder.pkl')

# 2. Initialize the detector
with vision.HandLandmarker.create_from_options(options) as detector:
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        frame_timestamp_ms = int(time.time() * 1000)

        result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        if result.hand_landmarks:
            frame = draw_landmarks_on_image(mp_image.numpy_view(), result)
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            wrist = hand[0]
            mcp = hand[9]

            scale = np.sqrt((mcp.x - wrist.x)**2 + (mcp.y - wrist.y)**2 + (mcp.z - wrist.z)**2)
            if scale == 0: scale = 1

            row = []
            for lm in hand:
                row.extend([
                    (lm.x - wrist.x) / scale,
                    (lm.y - wrist.y) / scale,
                    (lm.z - wrist.z) / scale
                ])

            # 2. Predict
            input_tensor = torch.FloatTensor(row).view(1, -1) # Shape (1, 63)
            with torch.no_grad():
                output = model(input_tensor)
                prediction = torch.argmax(output, dim=1).item()
                letter = label_encoder.inverse_transform([prediction])[0]
                confidence = torch.nn.functional.softmax(output, dim=1).max().item()
            
            cv2.putText(frame, f"{letter} ({confidence:.2f})", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        frame = cv2.resize(frame, (800, 400))

        cv2.imshow('MediaPipe Hand Landmarker', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()