from functools import lru_cache

from fastembed import TextEmbedding


MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load and cache the embedding model."""

    return TextEmbedding(
        model_name=MODEL_NAME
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
