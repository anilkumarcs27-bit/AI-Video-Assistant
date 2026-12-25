# AI Video Assistant

An end-to-end video and meeting intelligence assistant built with Streamlit, Whisper, Sarvam AI, LangChain, ChromaDB, and Google Gemini. Provide a YouTube URL, local file path, or uploaded recording to generate a transcript, title, summary, structured takeaways, and a grounded RAG chat interface.

## Features

- **Flexible Media Ingestion:** Accepts YouTube URLs, local file paths, or direct uploads (`.mp4`, `.mp3`, `.wav`, `.m4a`, `.mkv`, `.webm`, `.ogg`, `.flac`), normalizing audio to 16 kHz mono WAV in 10-minute chunks (`utils/audio_processor.py`).
- **Dual Speech-to-Text Routing (`core/transcriber.py`):**
  - **English:** Transcribes locally using OpenAI Whisper (`small` by default).
  - **Hinglish:** Translates Hinglish speech directly into English via Sarvam AI (`saaras:v2.5`), automatically slicing audio into 25-second pieces to stay within sync API limits.
  - **Cloud YouTube Fallback:** If YouTube blocks direct audio downloads from a cloud IP (e.g., `403 Forbidden`), automatically falls back to YouTube captions (`yt-dlp`) or Gemini's native YouTube processing (with non-verbatim notes fallback on `RECITATION`).
- **Meeting Intelligence (`core/summarizer.py`, `core/extractor.py`):**
  - Short session title generation from the opening transcript segment.
  - Map-Reduce bullet summarization over 3,000-character chunks.
  - Structured extraction of **Action Items** (task, owner, deadline), **Key Decisions**, and **Open Questions**.
- **Grounded Transcript Q&A (`core/vector_store.py`, `core/rag_engine.py`):**
  - Indexes 500-character transcript chunks locally using `all-MiniLM-L6-v2` embeddings and ChromaDB (`vector_db/`), resetting stale collections between runs.
  - Answers follow-up questions strictly from the top-4 retrieved chunks via an LCEL RAG chain.
- **Web UI & CLI:** Run interactively through the Streamlit dashboard (`app.py`) or terminal (`main.py`).

## Project Structure

```text
AI-Video-Assistant/
├── app.py                  # Streamlit web application & UI
├── main.py                 # CLI pipeline and interactive Q&A loop
├── core/
│   ├── llm.py              # Gemini LLM factory & .env / st.secrets config loader
│   ├── transcriber.py      # Whisper, Sarvam AI, and cloud YouTube fallback
│   ├── summarizer.py       # Title generation and Map-Reduce summarization
│   ├── extractor.py        # Action items, key decisions, and open questions
│   ├── vector_store.py     # Local HuggingFace embeddings & ChromaDB persistence
│   └── rag_engine.py       # LCEL retrieval-augmented Q&A chain
├── utils/
│   └── audio_processor.py  # yt-dlp download, pydub/FFmpeg conversion, and chunking
├── packages.txt            # System packages for Streamlit Cloud (ffmpeg)
├── requirements.txt        # Python dependencies
└── .gitignore
```

## Local Setup

### Prerequisites
- Python 3.10–3.13
- [FFmpeg](https://ffmpeg.org/) installed and available on your system `PATH`

### Installation

```bash
git clone https://github.com/anilkumarcs27-bit/AI-Video-Assistant.git
cd AI-Video-Assistant
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY="your-gemini-api-key"
GEMINI_MODEL="gemini-3.5-flash-lite"
WHISPER_MODEL="small"
SARVAM_API_KEY="your-sarvam-api-key"
SARVAM_STT_MODEL="saaras:v2.5"
```

> `SARVAM_API_KEY` is only required when selecting `hinglish` transcription.

### Running Locally

**Streamlit Web UI:**
```bash
python -m streamlit run app.py
```

**CLI Mode:**
```bash
python main.py
```

## Deploying on Streamlit Community Cloud

1. Push the repository to GitHub (the root `packages.txt` installs `ffmpeg` automatically).
2. In your Streamlit Cloud app, open **Settings → Secrets** and add:

```toml
GOOGLE_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
WHISPER_MODEL = "small"
SARVAM_API_KEY = "your-sarvam-api-key"
SARVAM_STT_MODEL = "saaras:v2.5"
```

*(Optional: if YouTube blocks cloud downloads on uncaptioned/private videos, you can either upload the media file directly in the sidebar or add `YOUTUBE_COOKIES` in Secrets.)*
