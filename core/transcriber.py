import os
import time
import requests
import whisper
from pydub import AudioSegment
from core.llm import get_config

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"

_model = None
_loaded_model_name = None


def _get_whisper_model_name() -> str:
    return get_config("WHISPER_MODEL", "small")


def _get_sarvam_config() -> tuple[str, str]:
    api_key = get_config("SARVAM_API_KEY")
    model = get_config("SARVAM_STT_MODEL", "saaras:v2.5")
    return api_key, model


def load_model():
    global _model, _loaded_model_name

    model_name = _get_whisper_model_name()
    if _model is None or _loaded_model_name != model_name:
        print(f"Loading Whisper model: {model_name} ...")
        _model = whisper.load_model(model_name)
        _loaded_model_name = model_name
        print("Whisper model loaded.")
    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    return result.get("text", "").strip()


def _send_to_sarvam(piece_path: str, api_key: str, model: str) -> str:
    """Send one <=30s WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": api_key}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": model, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\nSarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Sarvam sync API only accepts <=30s audio. We split this chunk into
    25-second pieces, send each separately, and join the transcripts.
    """
    api_key, sarvam_model = _get_sarvam_config()
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  -> Sarvam piece {i + 1}/{total_pieces} ...")
            full_text += _send_to_sarvam(piece_path, api_key, sarvam_model) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  -> Whisper (local model)
    - hinglish -> Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    if not chunks:
        raise ValueError("No audio chunks provided for transcription.")

    parts = []
    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language).strip()
        if text:
            parts.append(text)

    print("Transcription complete.")
    transcript = " ".join(parts).strip()
    if not transcript:
        raise RuntimeError("Transcription produced empty text. Check that the audio contains speech.")
    return transcript


def _normalize_youtube_url(url: str) -> str:
    url = url.strip()
    if "youtu.be/" in url:
        video_id = url.split("youtu.be/", 1)[1].split("?", 1)[0].split("&", 1)[0].strip("/")
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}"
    return url


def _fetch_youtube_captions(url: str) -> str:
    """Try fetching English YouTube captions without downloading audio/video."""
    import glob
    import json
    import tempfile
    import yt_dlp

    with tempfile.TemporaryDirectory() as tmp:
        opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "en-US", "en-GB"],
            "subtitlesformat": "json3",
            "outtmpl": os.path.join(tmp, "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
        except Exception:
            return ""

        files = sorted(glob.glob(os.path.join(tmp, "*.json3")))
        if not files:
            return ""

        try:
            with open(files[0], encoding="utf-8") as f:
                data = json.load(f)
            words = []
            for ev in data.get("events", []):
                for seg in ev.get("segs", []):
                    chunk = seg.get("utf8", "").replace("\n", " ").strip()
                    if chunk:
                        words.append(chunk)
            return " ".join(words).strip()
        except Exception:
            return ""


def transcribe_youtube_gemini(url: str, language: str = "english") -> str:
    """Fallback for cloud environments where YouTube blocks yt-dlp audio downloads."""
    from google import genai
    from google.genai import types

    canonical_url = _normalize_youtube_url(url)

    # 1. Fast path for English: fetch existing YouTube captions if available
    if language.lower() != "hinglish":
        captions = _fetch_youtube_captions(canonical_url)
        if captions:
            return captions

    # 2. Gemini native YouTube processing (bypasses cloud IP audio-download blocks)
    api_key = get_config("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in .env or Streamlit Secrets.")

    if language.lower() == "hinglish":
        prompts = [
            (
                "Listen to all spoken audio in this video and produce a complete verbatim "
                "transcript in English, translating any Hindi or Hinglish speech into natural English. "
                "Return only the transcript text."
            ),
            (
                "Listen to all spoken audio in this video and write detailed, comprehensive "
                "notes in English covering every spoken point, explanation, decision, example, and question."
            ),
        ]
    else:
        prompts = [
            (
                "Listen to all spoken audio in this video and produce a complete verbatim "
                "transcript. Return only the transcript text."
            ),
            (
                "Write detailed, comprehensive meeting or lecture notes covering every spoken point, "
                "explanation, decision, example, and question in this video in plain English prose."
            ),
        ]

    primary_model = get_config("GEMINI_MODEL", "gemini-3.5-flash-lite")
    models_to_try = [primary_model]
    for fallback in ("gemini-3.6-flash", "gemini-3.5-flash"):
        if fallback not in models_to_try:
            models_to_try.append(fallback)

    client = genai.Client(api_key=api_key)
    last_err = None

    for prompt in prompts:
        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=types.Content(
                            parts=[
                                types.Part(file_data=types.FileData(file_uri=canonical_url)),
                                types.Part(text=prompt),
                            ]
                        ),
                    )
                    text = (resp.text or "").strip()
                    if text:
                        return text
                    finish = resp.candidates[0].finish_reason if resp.candidates else None
                    last_err = RuntimeError(f"Empty response from {model_name} (finish_reason={finish})")
                    # If RECITATION blocked verbatim output, move immediately to non-verbatim prompt
                    if finish and "RECITATION" in str(finish):
                        break
                except Exception as exc:
                    last_err = exc
                    if "503" in str(exc) or "UNAVAILABLE" in str(exc):
                        time.sleep(2 * (attempt + 1))
                        continue
                    break
            else:
                continue
            if last_err and "RECITATION" in str(last_err):
                break

    raise RuntimeError(f"Gemini YouTube fallback failed: {last_err}") from last_err
