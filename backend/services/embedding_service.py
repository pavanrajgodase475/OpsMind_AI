from functools import lru_cache

from fastembed import TextEmbedding

from backend.core.config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load and cache the configured embedding model."""

    settings = get_settings()

    if settings.embedding_provider != "fastembed":
        raise RuntimeError(
            f"Unsupported embedding provider: {settings.embedding_provider}"
        )

    return TextEmbedding(
        model_name=settings.embedding_model
    )


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of text passages."""

    if not texts:
        return []

    model = get_embedding_model()
    embeddings = model.embed(texts)

    return [
        embedding.tolist()
        for embedding in embeddings
    ]


def generate_query_embedding(query: str) -> list[float]:
    """Generate an embedding for a search query."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    embedding = next(
        model.query_embed(query)
    )

    return embedding.tolist()