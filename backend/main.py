import os
import base64
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from emotion_engine import FocusLensEngine

app = FastAPI(
    title="FocusLens AI API",
    description="Gerçek Zamanlı Mikro-İfade ve Katılım Analizörü Backend Servisi",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "../model/focuslens_mobilenetv2.keras")
engine = FocusLensEngine(model_path=MODEL_PATH)

class FrameRequest(BaseModel):
    image_base64: str

def decode_base64_image(base64_str: str) -> np.ndarray:
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Görüntü çözümlenemedi.")
        return frame
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görüntü verisi: {exc}")

@app.get("/")
def health_check():
    return {"status": "online", "service": "FocusLens AI Engine"}

@app.post("/api/analyze-base64")
def analyze_base64_frame(payload: FrameRequest):
    frame = decode_base64_image(payload.image_base64)
    return engine.analyze_frame(frame)

@app.post("/api/analyze-upload")
async def analyze_uploaded_frame(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Yüklenen dosya geçerli bir görüntü değil.")
    return engine.analyze_frame(frame)

@app.post("/api/reset-session")
def reset_session():
    engine.focus_history.clear()
    return {"status": "reset", "message": "Oturum odak geçmişi sıfırlandı."}
