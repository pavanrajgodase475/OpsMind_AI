from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder


MODEL_NAME = "jinaai/jina-reranker-v1-turbo-en"


@lru_cache(maxsize=1)
def get_reranking_model():
    """Load and cache the cross-encoder model."""

    return TextCrossEncoder(
        model_name=MODEL_NAME
    )


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int | None = None,
) -> list[dict]:
    """
    Rerank retrieved document chunks using a cross-encoder.

    Original retrieval metadata is preserved.
    """

    if not query.strip():
        raise ValueError("Reranking query cannot be empty.")

    if not chunks:
        return []

    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive.")

    model = get_reranking_model()

    documents = [
        chunk["content"]
        for chunk in chunks
    ]

    scores = list(
        model.rerank(
            query=query,
            documents=documents,
        )
    )

    if len(scores) != len(chunks):
        raise RuntimeError(
            "Cross-encoder score count does not match chunk count."
        )

    reranked_chunks = []

    for chunk, score in zip(chunks, scores):
        updated_chunk = dict(chunk)
        updated_chunk["rerank_score"] = float(score)
        reranked_chunks.append(updated_chunk)

    reranked_chunks.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    for rank, chunk in enumerate(reranked_chunks, start=1):
        chunk["rerank_rank"] = rank

    if top_k is not None:
        reranked_chunks = reranked_chunks[:top_k]

    return reranked_chunks
