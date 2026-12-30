import os

import yt_dlp

from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "noplaylist": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as downloader:
        info = downloader.extract_info(url, download=True)
        downloaded_path = downloader.prepare_filename(info)

    return os.path.splitext(downloaded_path)[0] + ".wav"

# print(download_youtube_audio("https://www.youtube.com/watch?v=cd-Eb0XIdsg"))
    
def convert_to_wav(input_path: str, output_path: str) -> None:

        audio = AudioSegment.from_file(input_path)
        audio.export(output_path, format="wav")
        return output_path


def chunk_audio(input_path : str , chunk_length_ms: int = 60000) -> list:
    audio = AudioSegment.from_file(input_path)
    chunks = []
    for i in range(0, len(audio), chunk_length_ms):
        chunk = audio[i:i + chunk_length_ms]
        chunk_path = os.path.join(DOWNLOAD_DIR, f"chunk_{i // chunk_length_ms}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks 

def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks