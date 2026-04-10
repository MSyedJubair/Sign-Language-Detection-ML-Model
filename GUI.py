import tkinter as tk
from tkinter import ttk
import cv2
import time
import numpy as np
import torch
import torch.nn as nn
import pickle
from PIL import Image, ImageTk
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Model ---
class HandMLP(nn.Module):
    def __init__(self, input_size=63, num_classes=26):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)

# --- App ---
class SignLangApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Sign Language & Voice Assistant")
        self.root.geometry("1100x700")
        self.root.configure(bg="#121212")

        self.setup_style()

        self.load_resources()
        self.setup_mediapipe()

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_sign = tk.Frame(self.notebook, bg="#121212")
        self.tab_voice = tk.Frame(self.notebook, bg="#121212")

        self.notebook.add(self.tab_sign, text="Detect Sign Language")
        self.notebook.add(self.tab_voice, text="Detect Voice")

        self.setup_sign_tab()
        self.setup_voice_tab()

        self.cap = cv2.VideoCapture(0)
        self.update_video()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- DARK STYLE ---
    def setup_style(self):
        style = ttk.Style()
        style.theme_use("default")

        style.configure("TNotebook", background="#121212", borderwidth=0)
        style.configure("TNotebook.Tab",
                        background="#1f1f1f",
                        foreground="white",
                        padding=10)
        style.map("TNotebook.Tab",
                  background=[("selected", "#2a2a2a")])

    def load_resources(self):
        try:
            with open('label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)

            self.model = HandMLP()
            self.model.load_state_dict(torch.load('hand_model.pth'))
            self.model.eval()
        except Exception as e:
            print(f"Error loading models: {e}")

    def setup_mediapipe(self):
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.mp_hands = mp.tasks.vision.HandLandmarksConnections
        self.mp_drawing = mp.tasks.vision.drawing_utils
        self.mp_styles = mp.tasks.vision.drawing_styles

    def setup_sign_tab(self):
        self.video_label = tk.Label(self.tab_sign, bg="#121212")
        self.video_label.pack(pady=10)

        self.prediction_label = tk.Label(
            self.tab_sign,
            text="Prediction: None",
            font=("Segoe UI", 22, "bold"),
            fg="#00FFAA",
            bg="#121212"
        )
        self.prediction_label.pack(pady=10)

    def setup_voice_tab(self):
        label = tk.Label(
            self.tab_voice,
            text="Voice Recognition Module Coming Soon...",
            font=("Segoe UI", 18),
            fg="white",
            bg="#121212"
        )
        label.pack(expand=True)

    def draw_landmarks(self, image, result):
        annotated = image.copy()
        if not result.hand_landmarks:
            return annotated

        for hand_landmarks in result.hand_landmarks:
            self.mp_drawing.draw_landmarks(
                annotated,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )
        return annotated

    def process_prediction(self, result):
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            wrist = hand[0]
            mcp = hand[9]

            scale = np.sqrt((mcp.x - wrist.x)**2 + (mcp.y - wrist.y)**2 + (mcp.z - wrist.z)**2)
            if scale == 0:
                scale = 1

            row = []
            for lm in hand:
                row.extend([
                    (lm.x - wrist.x) / scale,
                    (lm.y - wrist.y) / scale,
                    (lm.z - wrist.z) / scale
                ])

            input_tensor = torch.FloatTensor(row).view(1, -1)

            with torch.no_grad():
                output = self.model(input_tensor)
                pred = torch.argmax(output, dim=1).item()
                letter = self.label_encoder.inverse_transform([pred])[0]
                conf = torch.nn.functional.softmax(output, dim=1).max().item()

                self.prediction_label.config(
                    text=f"Letter: {letter} ({conf:.2%})"
                )

    def update_video(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = int(time.time() * 1000)

            result = self.detector.detect_for_video(mp_image, timestamp)

            annotated = self.draw_landmarks(rgb, result)
            self.process_prediction(result)

            img = Image.fromarray(annotated)
            img = img.resize((800, 480))
            imgtk = ImageTk.PhotoImage(img)

            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_video)

    def on_closing(self):
        self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignLangApp(root)
    root.mainloop()