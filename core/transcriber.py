import whisper
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

model = None


def load_model():
    global model
    if model is None:
        model = whisper.load_model(WHISPER_MODEL)
        print(f"Loaded Whisper model: {WHISPER_MODEL}")
    return model


def transcribe_chunk(
    chunk_path: str, translate: bool = False, language: str = None
) -> str:
    model = load_model()
    task = "translate" if translate else "transcribe"
    result = model.transcribe(chunk_path, task=task, language=language)
    return result["text"]


def transcribe_all(
    chunks: list, translate: bool = False, language: str = None
) -> str:
    transcriptions = []
    for chunk_path in chunks:
        transcription = transcribe_chunk(
            chunk_path, translate=translate, language=language
        ).strip()
        if transcription:
            transcriptions.append(transcription)
    return " ".join(transcriptions)
