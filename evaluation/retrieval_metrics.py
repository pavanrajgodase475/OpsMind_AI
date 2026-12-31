import math


def reciprocal_rank(
    ranked_ids: list[int],
    relevant_ids: set[int],
) -> float:
    """Calculate reciprocal rank of the first relevant result."""

    for rank, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def recall_at_k(
    ranked_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Calculate Recall@K."""

    if k < 1:
        raise ValueError("k must be positive.")

    if not relevant_ids:
        return 0.0

    retrieved_relevant = len(
        set(ranked_ids[:k]) & relevant_ids
    )

    return retrieved_relevant / len(relevant_ids)


def ndcg_at_k(
    ranked_ids: list[int],
    relevance: dict[int, int],
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain at K."""

    if k < 1:
        raise ValueError("k must be positive.")

    if not relevance:
        return 0.0

    dcg = 0.0

    for rank, item_id in enumerate(ranked_ids[:k], start=1):
        rel = relevance.get(item_id, 0)

        dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_scores = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    idcg = sum(
        (2**rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_scores, start=1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def evaluate_ranking(
    ranked_ids: list[int],
    relevant_ids: set[int],
    relevance: dict[int, int],
    k: int = 5,
) -> dict:
    """Calculate all retrieval evaluation metrics."""

    return {
        "mrr": reciprocal_rank(
            ranked_ids,
            relevant_ids,
        ),
        f"recall@{k}": recall_at_k(
            ranked_ids,
            relevant_ids,
            k,
        ),
        f"ndcg@{k}": ndcg_at_k(
            ranked_ids,
            relevance,
            k,
        ),
    }
