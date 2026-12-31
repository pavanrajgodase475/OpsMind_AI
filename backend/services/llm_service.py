from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.core.config import get_settings


def get_llm_configuration(settings=None) -> tuple[str, str]:
    """Return the configured LLM provider and model name."""

    if settings is None:
        settings = get_settings()

    provider = settings.llm_provider.strip().lower()

    if provider == "groq":
        return provider, settings.groq_model

    if provider == "gemini":
        return provider, settings.gemini_model

    raise RuntimeError(
        f"Unsupported LLM_PROVIDER: {provider}"
    )


@lru_cache(maxsize=1)
def get_llm():
    """Initialize and cache the configured language model."""

    settings = get_settings()
    provider, model_name = get_llm_configuration(settings)

    if provider == "groq":
        if not settings.groq_api_key.strip():
            raise RuntimeError(
                "Groq API key is missing. Check your .env file."
            )

        return ChatGroq(
            model=model_name,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=2,
        )

    if provider == "gemini":
        if not settings.google_api_key.strip():
            raise RuntimeError(
                "Google API key is missing. Check your .env file."
            )

        return ChatGoogleGenerativeAI(
            model=model_name,
            api_key=settings.google_api_key,
            max_retries=2,
        )

    raise RuntimeError(
        f"Unsupported LLM_PROVIDER: {provider}"
    )