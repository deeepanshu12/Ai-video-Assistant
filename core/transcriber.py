import whisper
import os 

WHISPER_MODEL = os.getenv("WISPER_MODEL", "small")

model = None

def load_model():
    global model
    if model is None :
        model = whisper.load_model(WHISPER_MODEL)
        print(f"Loaded Whisper model: {WHISPER_MODEL}")
    return model  

def transcribe_chunk(chunk_path: str , translate: bool = False) -> str:
    model = load_model()
    task = "translate" if translate else "transcribe"
    result = model.transcribe(chunk_path, task=task)
    return result["text"]

def transcribe_all(chunks : list , translate : bool = False) -> str:
    full_transcription = ""
    for chunk_path in chunks:
        transcription = transcribe_chunk(chunk_path, translate=translate)
        full_transcription += transcription + " "
    return full_transcription.strip()
