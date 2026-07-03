import tensorflow as tf
import numpy as np
import cv2
from app.utils.preprocessing import preprocess_frame

MODEL_PATH = "model/xception_deepfake_model_final.h5"

print("🔹 Loading Xception model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

def predict_video(video_path):
    """
    Pipeline inference lengkap:
    1. Buka video
    2. Extract frame dengan frame_skip = 5
    3. Preprocess setiap frame (face detection + resize + normalisasi)
    4. Predict dengan model
    5. Average semua prediksi
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video {video_path}")
        return 0.5
    
    predictions = []
    frame_count = 0
    frame_skip = 5  # Ambil 1 frame setiap 5 frame
    max_frames = 50  # Batasi maksimal 50 frame untuk efisiensi
    
    print(f"📹 Processing video: {video_path}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Hanya proses setiap frame_skip frame
        if frame_count % frame_skip == 0:
            # Preprocessing lengkap
            processed = preprocess_frame(frame)
            
            if processed is not None:
                # Predict
                pred = model.predict(processed, verbose=0)[0][0]
                predictions.append(pred)
                
                # Log progress
                if len(predictions) % 10 == 0:
                    print(f"  Processed {len(predictions)} faces")
                
                # Batasi jumlah frame
                if len(predictions) >= max_frames:
                    print(f"  Reached max frames ({max_frames})")
                    break
        
        frame_count += 1
    
    cap.release()
    
    # Handle jika tidak ada wajah terdeteksi
    if len(predictions) == 0:
        print("⚠️ No faces detected in video")
        return 0.5
    
    # Average semua prediksi
    final_score = float(np.mean(predictions))
    print(f"✅ Final score: {final_score:.4f} ({len(predictions)} faces)")
    
    return final_score