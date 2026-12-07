import io
import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from TTS.api import TTS
import uvicorn

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[S.H.A.K.U.N.I.] Loading XTTS-v2 on {device}...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
REF_WAV = os.path.join(os.path.dirname(__file__), "jarvis_ref.wav")

class SpeakRequest(BaseModel):
    text: str

@app.post("/tts")
def speak(req: SpeakRequest):
    if not os.path.exists(REF_WAV):
        raise HTTPException(status_code=404, detail="jarvis_ref.wav missing")
    clean_text = req.text.replace("S.H.A.K.U.N.I.", "Shakuni").strip()
    audio_buffer = io.BytesIO()
    tts.tts_to_file(
        text=clean_text,
        speaker_wav=REF_WAV,
        language="en",
        file_path=audio_buffer
    )
    audio_buffer.seek(0)
    return Response(content=audio_buffer.read(), media_type="audio/wav")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)