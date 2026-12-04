import os
import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloades"
CHUNKS_DIR = os.path.join(DOWNLOAD_DIR, "chunks")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(CHUNKS_DIR, exist_ok=True)


def _clean_source(source: str) -> str:
    return source.strip().strip('"').strip("'")


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "noplaylist": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base, _ = os.path.splitext(ydl.prepare_filename(info))
        wav_path = f"{base}.wav"

        if not os.path.exists(wav_path):
            for dl in info.get("requested_downloads", []):
                fp = dl.get("filepath")
                if fp and os.path.exists(fp):
                    wav_path = fp
                    break

    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Downloaded YouTube audio WAV not found at: {wav_path}")

    return wav_path


def convert_to_wav(input_path: str) -> str:
    """Convert any local audio/video file to 16kHz mono WAV format using pydub."""
    input_path = _clean_source(input_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Local media file not found: {input_path}")

    stem = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(DOWNLOAD_DIR, f"{stem}_converted.wav")
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError(f"Audio file is empty: {wav_path}")

    # Normalize to 16kHz mono for consistent Whisper / Sarvam chunk sizing
    audio = audio.set_channels(1).set_frame_rate(16000)
    chunk_ms = chunk_minutes * 60 * 1000
    stem = os.path.splitext(os.path.basename(wav_path))[0]

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start: start + chunk_ms]
        chunk_path = os.path.join(CHUNKS_DIR, f"{stem}_chunk_{i}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    source = _clean_source(source)
    if not source:
        raise ValueError("Please provide a YouTube URL or local file path.")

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
