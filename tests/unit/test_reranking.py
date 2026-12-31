import pytest

import backend.services.reranking_service as reranking_service


def make_chunk(chunk_id, content):
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "sample_operations.pdf",
        "file_type": "pdf",
        "page_number": 1,
        "content": content,
        "similarity_score": 0.85,
        "hybrid_score": 0.025,
    }


class FakeRerankingModel:
    def __init__(self, scores):
        self.scores = scores
        self.received_query = None
        self.received_documents = None

    def rerank(self, query, documents):
        self.received_query = query
        self.received_documents = documents
        return self.scores


def test_reranking_sorts_by_highest_score(monkeypatch):
    chunks = [
        make_chunk(1, "Office expenses"),
        make_chunk(2, "Electricity expenses"),
        make_chunk(3, "Software subscriptions"),
    ]

    fake_model = FakeRerankingModel(
        scores=[-2.5, -0.2, -1.1]
    )

    monkeypatch.setattr(
        reranking_service,
        "get_reranking_model",
        lambda: fake_model,
    )

    results = reranking_service.rerank_chunks(
        query="Find underutilized resources",
        chunks=chunks,
    )

    assert [
        item["chunk_id"] for item in results
    ] == [2, 3, 1]

    assert [
        item["rerank_rank"] for item in results
    ] == [1, 2, 3]


def test_reranking_preserves_original_metadata(monkeypatch):
    chunks = [
        make_chunk(5, "Monthly expense audit"),
    ]

    fake_model = FakeRerankingModel(
        scores=[-0.35]
    )

    monkeypatch.setattr(
        reranking_service,
        "get_reranking_model",
        lambda: fake_model,
    )

    results = reranking_service.rerank_chunks(
        query="Find expense audit information",
        chunks=chunks,
    )

    result = results[0]

    assert result["chunk_id"] == 5
    assert result["document_id"] == 1
    assert result["filename"] == "sample_operations.pdf"
    assert result["file_type"] == "pdf"
    assert result["page_number"] == 1
    assert result["content"] == "Monthly expense audit"
    assert result["similarity_score"] == 0.85
    assert result["hybrid_score"] == 0.025

    assert result["rerank_score"] == pytest.approx(-0.35)
    assert result["rerank_rank"] == 1


def test_reranking_returns_empty_list_for_empty_chunks(
    monkeypatch,
):
    def model_should_not_load():
        pytest.fail("Model should not load for empty chunks.")

    monkeypatch.setattr(
        reranking_service,
        "get_reranking_model",
        model_should_not_load,
    )

    results = reranking_service.rerank_chunks(
        query="Find expenses",
        chunks=[],
    )

    assert results == []


def test_reranking_rejects_empty_query():
    with pytest.raises(ValueError):
        reranking_service.rerank_chunks(
            query="   ",
            chunks=[make_chunk(1, "Office expenses")],
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_reranking_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        reranking_service.rerank_chunks(
            query="Find expenses",
            chunks=[make_chunk(1, "Office expenses")],
            top_k=top_k,
        )


def test_reranking_respects_top_k(monkeypatch):
    chunks = [
        make_chunk(1, "Office expenses"),
        make_chunk(2, "Electricity expenses"),
        make_chunk(3, "Software subscriptions"),
    ]

    fake_model = FakeRerankingModel(
        scores=[-2.5, -0.2, -1.1]
    )

    monkeypatch.setattr(
        reranking_service,
        "get_reranking_model",
        lambda: fake_model,
    )

    results = reranking_service.rerank_chunks(
        query="Find expenses",
        chunks=chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert [
        item["chunk_id"] for item in results
    ] == [2, 3]


def test_reranking_rejects_mismatched_score_count(monkeypatch):
    chunks = [
        make_chunk(1, "Office expenses"),
        make_chunk(2, "Electricity expenses"),
    ]

    fake_model = FakeRerankingModel(
        scores=[-0.5]
    )

    monkeypatch.setattr(
        reranking_service,
        "get_reranking_model",
        lambda: fake_model,
    )

    with pytest.raises(RuntimeError):
        reranking_service.rerank_chunks(
            query="Find expenses",
            chunks=chunks,
        )
