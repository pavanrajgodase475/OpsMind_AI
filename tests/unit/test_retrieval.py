from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.services.retrieval_service import (
    RRF_K,
    _reciprocal_rank_fusion,
)


def make_row(chunk_id, content, score):
    chunk = SimpleNamespace(
        id=chunk_id,
        document_id=1,
        chunk_index=chunk_id - 1,
        page_number=1,
        content=content,
    )

    uploaded_at = datetime(
        2026, 12, 28, tzinfo=timezone.utc
    )

    return (
        chunk,
        "sample_operations.pdf",
        "pdf",
        uploaded_at,
        score,
    )


def test_rrf_combines_vector_and_keyword_scores():
    vector_results = [
        make_row(1, "Office expenses", 0.1),
        make_row(2, "Electricity expenses", 0.2),
    ]

    keyword_results = [
        make_row(2, "Electricity expenses", 0.3),
        make_row(3, "Software subscriptions", 0.4),
    ]

    results = _reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    by_id = {
        result["chunk_id"]: result
        for result in results
    }

    combined = by_id[2]

    assert combined["vector_rank"] == 2
    assert combined["keyword_rank"] == 1

    expected_score = (
        1 / (RRF_K + 2)
        + 1 / (RRF_K + 1)
    )

    assert combined["hybrid_score"] == pytest.approx(
        expected_score
    )


def test_rrf_preserves_vector_only_results():
    results = _reciprocal_rank_fusion(
        [make_row(1, "Office expenses", 0.1)],
        [],
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1
    assert results[0]["vector_rank"] == 1
    assert results[0]["keyword_rank"] is None
    assert results[0]["similarity_score"] == pytest.approx(0.9)


def test_rrf_preserves_keyword_only_results():
    results = _reciprocal_rank_fusion(
        [],
        [make_row(3, "Software subscriptions", 0.4)],
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 3
    assert results[0]["vector_rank"] is None
    assert results[0]["keyword_rank"] == 1
    assert results[0]["distance"] is None
    assert results[0]["similarity_score"] is None


def test_rrf_sorts_by_combined_score():
    vector_results = [
        make_row(1, "Office expenses", 0.1),
        make_row(2, "Electricity expenses", 0.2),
    ]

    keyword_results = [
        make_row(2, "Electricity expenses", 0.3),
        make_row(3, "Software subscriptions", 0.4),
    ]

    results = _reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    ranked_ids = [
        result["chunk_id"]
        for result in results
    ]

    assert ranked_ids == [2, 1, 3]


def test_rrf_preserves_chunk_metadata():
    results = _reciprocal_rank_fusion(
        [make_row(5, "Monthly expense audit", 0.15)],
        [],
    )

    result = results[0]

    assert result["document_id"] == 1
    assert result["filename"] == "sample_operations.pdf"
    assert result["file_type"] == "pdf"
    assert result["chunk_index"] == 4
    assert result["page_number"] == 1
    assert result["content"] == "Monthly expense audit"
    assert result["distance"] == pytest.approx(0.15)

# --------------------------------------------------
# RETRIEVAL INPUT VALIDATION TESTS
# --------------------------------------------------

from backend.services.retrieval_service import (
    retrieve_relevant_chunks,
)


def test_retrieval_rejects_empty_query():
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="",
            db=None,
        )


@pytest.mark.parametrize("top_k", [0, 21])
def test_retrieval_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="Office expenses",
            db=None,
            top_k=top_k,
        )


def test_retrieval_rejects_invalid_document_id():
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="Office expenses",
            db=None,
            document_id=0,
        )


def test_retrieval_rejects_empty_file_type():
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="Office expenses",
            db=None,
            file_type="   ",
        )
