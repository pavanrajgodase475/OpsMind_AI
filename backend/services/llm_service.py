from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.core.config import get_settings


@lru_cache(maxsize=1)
def get_llm():

    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    # Primary provider: Groq
    if provider == "groq":

        if not settings.groq_api_key.strip():
            raise RuntimeError(
                "Groq API key is missing. Check your .env file."
            )

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=2,
        )

    # Alternative provider: Gemini
    elif provider == "gemini":

        if not settings.google_api_key.strip():
            raise RuntimeError(
                "Google API key is missing. Check your .env file."
            )

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.google_api_key,
            max_retries=2,
        )

    else:
        raise RuntimeError(
            f"Unsupported LLM_PROVIDER: {provider}"
        )
