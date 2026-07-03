import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

# ✅ Path ke file model yang sudah Anda simpan
MODEL_PATH = os.path.join("app", "utils", "blaze_face_short_range.tflite")

# Cek apakah file ada
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model tidak ditemukan di {MODEL_PATH}")

print(f"✅ Model MediaPipe ditemukan di: {MODEL_PATH}")

# Load face detector
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5
)
face_detector = vision.FaceDetector.create_from_options(options)

IMG_SIZE = 224

def preprocess_frame(frame):
    """
    Pipeline preprocessing (SAMA PERSIS dengan Kaggle)
    """
    try:
        # Konversi frame ke MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        
        # Face detection
        detection_result = face_detector.detect(mp_image)
        
        if not detection_result.detections:
            return None
        
        # Ambil deteksi pertama
        detection = detection_result.detections[0]
        bbox = detection.bounding_box
        h, w, _ = frame.shape
        
        # Hitung koordinat
        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)
        x2 = min(w, x1 + bbox.width)
        y2 = min(h, y1 + bbox.height)
        
        # Crop wajah
        face = rgb_frame[y1:y2, x1:x2]
        
        if face.size == 0:
            return None
        
        # Resize
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        
        # Normalisasi
        face = face.astype("float32") / 255.0
        
        # Batch dimension
        face = np.expand_dims(face, axis=0)
        
        return face
        
    except Exception as e:
        print(f"Error preprocessing: {e}")
        return None