from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import backend.services.rag_service as rag_service


def make_chunk(chunk_id=1, page_number=2):
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "sample_operations.pdf",
        "file_type": "pdf",
        "uploaded_at": datetime(
            2026, 12, 28, tzinfo=timezone.utc
        ),
        "page_number": page_number,
        "content": "Unused subscriptions should be reviewed.",
        "similarity_score": 0.87,
        "vector_rank": 1,
        "keyword_rank": 2,
        "hybrid_score": 0.032,
        "rerank_score": -0.25,
        "rerank_rank": 1,
    }


class FakeLLM:
    def __init__(self, response_content):
        self.response_content = response_content
        self.received_messages = None

    async def ainvoke(self, messages):
        self.received_messages = messages
        return SimpleNamespace(
            content=self.response_content
        )


def test_extract_response_text_from_string():
    result = rag_service.extract_response_text(
        "OpsMind AI answer"
    )

    assert result == "OpsMind AI answer"


def test_extract_response_text_from_content_blocks():
    content = [
        {"type": "text", "text": "First paragraph."},
        {"type": "text", "text": "Second paragraph."},
        {"type": "image", "data": "ignored"},
    ]

    result = rag_service.extract_response_text(content)

    assert result == (
        "First paragraph.\nSecond paragraph."
    )


def test_extract_response_text_from_mixed_list():
    content = [
        "First part.",
        {"text": "Second part."},
        {"other": "ignored"},
    ]

    result = rag_service.extract_response_text(content)

    assert result == "First part.\nSecond part."


def test_extract_response_text_from_other_content():
    result = rag_service.extract_response_text(123)

    assert result == "123"


@pytest.mark.asyncio
async def test_answer_question_rejects_empty_query():
    with pytest.raises(ValueError):
        await rag_service.answer_question(
            query="   ",
            db=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, 21])
async def test_answer_question_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        await rag_service.answer_question(
            query="Find unused resources",
            db=None,
            top_k=top_k,
        )


@pytest.mark.asyncio
async def test_answer_question_returns_no_context_when_retrieval_is_empty(
    monkeypatch,
):
    def fake_retrieval(**kwargs):
        return []

    def llm_should_not_load():
        pytest.fail("LLM should not load without context.")

    monkeypatch.setattr(
        rag_service,
        "retrieve_relevant_chunks",
        fake_retrieval,
    )

    monkeypatch.setattr(
        rag_service,
        "get_llm",
        llm_should_not_load,
    )

    result = await rag_service.answer_question(
        query="Find unused resources",
        db=None,
    )

    assert result["status"] == "no_context"
    assert result["sources"] == []
    assert "could not find relevant information" in (
        result["answer"].lower()
    )


@pytest.mark.asyncio
async def test_answer_question_returns_no_context_when_reranking_is_empty(
    monkeypatch,
):
    monkeypatch.setattr(
        rag_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: [make_chunk()],
    )

    monkeypatch.setattr(
        rag_service,
        "rerank_chunks",
        lambda **kwargs: [],
    )

    def llm_should_not_load():
        pytest.fail("LLM should not load without reranked context.")

    monkeypatch.setattr(
        rag_service,
        "get_llm",
        llm_should_not_load,
    )

    result = await rag_service.answer_question(
        query="Find unused resources",
        db=None,
    )

    assert result["status"] == "no_context"
    assert result["sources"] == []


@pytest.mark.asyncio
async def test_answer_question_builds_context_and_sources(
    monkeypatch,
):
    chunks = [
        make_chunk(chunk_id=10, page_number=2),
        {
            **make_chunk(chunk_id=11, page_number=None),
            "content": "Electricity monitoring is recommended.",
            "rerank_score": -0.65,
            "rerank_rank": 2,
        },
    ]

    captured_retrieval = {}

    def fake_retrieval(**kwargs):
        captured_retrieval.update(kwargs)
        return chunks

    def fake_reranking(**kwargs):
        assert kwargs["query"] == "Find operational improvements"
        assert kwargs["chunks"] == chunks
        assert kwargs["top_k"] == 2
        return chunks

    fake_llm = FakeLLM(
        "The report recommends reviewing unused subscriptions."
    )

    monkeypatch.setattr(
        rag_service,
        "retrieve_relevant_chunks",
        fake_retrieval,
    )

    monkeypatch.setattr(
        rag_service,
        "rerank_chunks",
        fake_reranking,
    )

    monkeypatch.setattr(
        rag_service,
        "get_llm",
        lambda: fake_llm,
    )

    result = await rag_service.answer_question(
        query="Find operational improvements",
        db=None,
        top_k=2,
    )

    # Verify retrieval candidate count.
    assert captured_retrieval["top_k"] == 8

    # Verify LLM response.
    assert result["status"] == "success"
    assert result["answer"] == (
        "The report recommends reviewing unused subscriptions."
    )

    # Verify both messages were sent to the LLM.
    messages = fake_llm.received_messages

    assert len(messages) == 2

    system_prompt = messages[0].content
    human_prompt = messages[1].content

    assert "GROUNDING RULES" in system_prompt
    assert "CITATION RULES" in system_prompt
    assert "Never invent facts" in system_prompt

    assert "[Source 1:" in human_prompt
    assert "File: sample_operations.pdf" in human_prompt
    assert "Page: 2" in human_prompt
    assert "Page: Not available" in human_prompt
    assert "USER QUESTION:" in human_prompt
    assert "Find operational improvements" in human_prompt

    # Verify source attribution.
    assert len(result["sources"]) == 2

    first_source = result["sources"][0]

    assert first_source["document_id"] == 1
    assert first_source["chunk_id"] == 10
    assert first_source["filename"] == "sample_operations.pdf"
    assert first_source["file_type"] == "pdf"
    assert first_source["page_number"] == 2
    assert first_source["similarity_score"] == 0.87
    assert first_source["vector_rank"] == 1
    assert first_source["keyword_rank"] == 2
    assert first_source["hybrid_score"] == 0.032
    assert first_source["rerank_score"] == -0.25
    assert first_source["rerank_rank"] == 1
