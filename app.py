from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import base64

from audio_utils import base64_to_wav, load_audio
from model import predict_ai, detect_language

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AudioRequest(BaseModel):
    audioFormat: str
    audioBase64: str


@app.post("/api/voice-detection")
async def voice_detection(data: AudioRequest):

    # Convert base64 to wav
    wav_io = base64_to_wav(data.audioBase64)

    # Load audio
    audio = load_audio(wav_io)

    # Detect language
    language = detect_language(audio)

    # Predict AI or Human
    prob_ai = predict_ai(audio)

    classification = "AI_GENERATED" if prob_ai > 0.45 else "HUMAN"

    return {
        "status": "success",
        "language": language,
        "classification": classification,
        "confidenceScore": float(prob_ai)
    }