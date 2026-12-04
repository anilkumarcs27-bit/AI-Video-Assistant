import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model instance from environment variables."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set in environment / .env. "
            "Please add a valid Gemini API key to .env."
        )

    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
    )
