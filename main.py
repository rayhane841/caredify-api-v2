import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.signal import butter, filtfilt
import tensorflow as tf
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="CAREDIFY API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Charger le modèle au démarrage
model = None
model_loaded = False

def load_model_safe():
    global model
    try:
        logger.info("🔹 Loading ECG model...")
        
        # Essayer .h5 en premier (plus fiable)
        if os.path.exists("model_a_1lead.h5"):
            logger.info("🔹 Found model_a_1lead.h5, loading...")
            model = tf.keras.models.load_model("model_a_1lead.h5", compile=False)
            logger.info("✅ Model loaded from model_a_1lead.h5")
            return True
        
        # Fallback .keras
        if os.path.exists("model_a_1lead.keras"):
            logger.info("🔹 Found model_a_1lead.keras, loading...")
            model = tf.keras.models.load_model("model_a_1lead.keras", compile=False)
            logger.info("✅ Model loaded from model_a_1lead.keras")
            return True
        
        logger.error("❌ No model file found")
        return False
    except Exception as e:
        logger.error(f"❌ Failed to load model: {type(e).__name__}: {e}")
        return False

model_loaded = load_model_safe()

CLASSES = ["normal", "suspect", "critique"]

class EcgInput(BaseModel):
    signal: list[float] = Field(..., min_length=50, max_length=1000)
    sampling_rate: int = Field(default=125, ge=50, le=500)
    patient_id: str = Field(default="")

def preprocess(signal: list, fs: int = 125):
    sig = np.array(signal, dtype=np.float32)
    try:
        nyq = fs / 2
        b, a = butter(4, [0.5 / nyq, 40.0 / nyq], btype='band')
        sig = filtfilt(b, a, sig)
    except:
        pass
    
    std = np.std(sig)
    if std > 1e-8:
        sig = (sig - np.mean(sig)) / std
    
    target_length = 187
    if len(sig) >= target_length:
        center = len(sig) // 2
        start = max(0, center - target_length // 2)
        seg = sig[start:start + target_length]
        if len(seg) < target_length:
            seg = np.pad(seg, (0, target_length - len(seg)))
    else:
        seg = np.pad(sig, (0, target_length - len(sig)))
    
    return seg.reshape(1, target_length, 1).astype(np.float32)

@app.get("/")
def root():
    return {"status": "CAREDIFY API v2.0", "model_loaded": model_loaded}

@app.get("/health")
def health():
    return {"status": "ok" if model_loaded else "unhealthy", "model_loaded": model_loaded}

@app.post("/analyze")
async def analyze(data: EcgInput):
    if not model_loaded or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        segment = preprocess(data.signal, data.sampling_rate)
        probs = model.predict(segment, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        
        return {
            "patient_id": data.patient_id,
            "class": CLASSES[class_idx],
            "score": float(probs[class_idx]),
            "probabilities": {
                "normal": round(float(probs[0]), 4),
                "suspect": round(float(probs[1]), 4),
                "critique": round(float(probs[2]), 4),
            },
            "is_alert": class_idx == 2,
            "confidence": f"{float(probs[class_idx]) * 100:.1f}%"
        }
    except Exception as e:
        logger.error(f"❌ Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")