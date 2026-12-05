import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_config(key: str, default: str = "") -> str:
    """Read configuration from environment / .env, falling back to Streamlit Secrets."""
    load_dotenv()
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        secret_val = st.secrets.get(key, "")
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model instance from environment or Streamlit Secrets."""
    api_key = get_config("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set in .env or Streamlit Secrets. "
            "Please add a valid Gemini API key."
        )

    model = get_config("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
    )
