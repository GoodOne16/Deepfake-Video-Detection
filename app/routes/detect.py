import os
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from app.services.inference import predict_video

router = APIRouter()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@router.post("/predict")
async def detect(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    score = predict_video(file_path)

    label = "REAL" if score >= 0.5 else "FAKE"
    fake_probability = 1 - score

    if score >= 0.80 or score <= 0.20:
        confidence = "High"
    elif score >= 0.60 or score <= 0.40:
        confidence = "Medium"
    else:
        confidence = "Low"

    os.remove(file_path)

    return JSONResponse({
        "score": round(score, 2),
        "label": label,
        "fake_probability": round(fake_probability, 2),
        "confidence": confidence
    })
