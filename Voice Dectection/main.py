import sounddevice as sd
import numpy as np
import queue, cv2, os
import threading
from faster_whisper import WhisperModel

# Audio settings
sample_rate = 16000
block_duration = 0.5
chunk_duration = 2
channels = 1

frames_per_block = int(sample_rate * block_duration)
frames_per_chunk = int(sample_rate * chunk_duration)

# Queue & buffer
audio_queue = queue.Queue()
audio_buffer = []

# Whisper model
model_size = "small"
model = WhisperModel(model_size, device="cpu", compute_type="int8")

# Voice detection threshold (tune this)
ENERGY_THRESHOLD = 0.0001


def show_alphabet_sign(text):
    # 1. Clean the text (remove punctuation and make lowercase)
    clean_text = "".join(filter(str.isalnum, text)).lower()
    
    for letter in clean_text:
        # 2. Define the path to your image/video
        # Change '.jpg' to '.mp4' if you are using videos
        file_path = f"asl_dataset/{letter}/{letter}.jpeg" 
        
        if os.path.exists(file_path):
            print(f"Showing sign for: {letter}")
            
            # 3. Display the file
            img = cv2.imread(file_path)
            if img is not None:
                cv2.imshow("Sign Language Output", img)
                
                # Wait for 500ms (0.5 seconds) per letter so the user can read it
                if cv2.waitKey(500) & 0xFF == ord('q'):
                    break
            else:
                print(f"Failed to load image: {file_path}")
        else:
            print(f"File not found: {file_path}")
            
    # Optional: Clear the window after a word is finished
    # cv2.destroyAllWindows()

# 🎤 Audio callback (runs in real-time)
def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


# 🔊 Simple voice activity detection
def is_speech(audio_chunk):
    energy = np.linalg.norm(audio_chunk) / len(audio_chunk)
    print(f"DEBUG: Current Energy: {energy:.6f}") # Add this line

    segments, info = model.transcribe(audio_chunk, language="en", beam_size=1)

    segments = list(segments)

    if len(segments) == 0:
        print("❓ Sound detected, but no words understood.")
    else:
        for segment in segments:
            if segment.text.strip():
                print(f"📝 {segment.text}")

    return energy > ENERGY_THRESHOLD




# 🧠 Processing thread
def process_audio():
    global audio_buffer

    while True:
        data = audio_queue.get()
        audio_buffer.extend(data.flatten())

        # When enough data is collected → process
        if len(audio_buffer) >= frames_per_chunk:
            chunk = np.array(audio_buffer[:frames_per_chunk])
            audio_buffer = audio_buffer[frames_per_chunk:]

            # Check if speech exists
            if is_speech(chunk):
                print("🟢 Speech detected")

                # Normalize audio
                chunk = chunk.astype(np.float32)

                # Transcribe
                segments, _ = model.transcribe(chunk, language="en")

                for segment in segments:
                    print(f"📝 {segment.text}")
                    show_alphabet_sign(segment.text)

            else:
                print("⚪ Silence")


# 🚀 Start stream
def start_stream():
    with sd.InputStream(
        device=10,
        samplerate=sample_rate,
        channels=channels,
        blocksize=frames_per_block,
        callback=audio_callback,
    ):
        print("🎙️ Listening... Press Ctrl+C to stop")
        threading.Thread(target=process_audio, daemon=True).start()

        while True:
            pass


if __name__ == "__main__":
    start_stream()