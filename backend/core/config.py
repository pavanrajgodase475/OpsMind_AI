
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application
    app_name: str = "OpsMind AI"
    app_env: str = "development"
    debug: bool = False

    # LLM configuration
    llm_provider: Literal["groq", "gemini"] = "groq"

    # Groq
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    # Gemini
    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Embeddings
    embedding_provider: Literal["fastembed"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Database
    database_url: str = ""

    # Vector database
    vector_store: Literal["pgvector"] = "pgvector"

    # API
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000

    # Security and frontend
    cors_origins: str = "http://localhost:5173"

    # Authentication and JWT
    jwt_secret: str = ""
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
