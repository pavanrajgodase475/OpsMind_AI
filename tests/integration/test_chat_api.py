from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.database.connection import get_db
from backend.core.security import get_current_user
from backend.api import chat as chat_api


@pytest.fixture
def client():
    def override_get_db():
        yield object()

    test_user = SimpleNamespace(
        id=1,
        email="user@test.com",
        full_name="Test User",
        role="user",
        is_active=True,
    )

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: test_user

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous_overrides)


def mock_groq_settings(monkeypatch):
    settings = SimpleNamespace(
        llm_provider="groq",
        groq_model="openai/gpt-oss-20b",
        gemini_model="gemini-test-model",
    )
    monkeypatch.setattr(chat_api, "get_settings", lambda: settings)


def sample_rag_result():
    return {
        "answer": "The report identifies unused software subscriptions.",
        "status": "success",
        "sources": [
            {
                "document_id": 1,
                "chunk_id": 4,
                "filename": "sample_operations.pdf",
                "file_type": ".pdf",
                "uploaded_at": datetime(
                    2026, 12, 30, 10, 0, tzinfo=timezone.utc
                ),
                "page_number": 2,
                "similarity_score": 0.85,
                "vector_rank": 1,
                "keyword_rank": 2,
                "hybrid_score": 0.032,
                "rerank_score": 4.25,
                "rerank_rank": 1,
            }
        ],
    }


def test_chat_success(client, monkeypatch):
    mock_groq_settings(monkeypatch)

    mocked_answer = AsyncMock(return_value=sample_rag_result())
    monkeypatch.setattr(chat_api, "answer_question", mocked_answer)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Which subscriptions are unused?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "The report identifies unused software subscriptions."
    )
    assert data["model"] == "openai/gpt-oss-20b"
    assert data["status"] == "success"
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_id"] == 1
    assert data["sources"][0]["chunk_id"] == 4

    mocked_answer.assert_awaited_once_with(
        query="Which subscriptions are unused?",
        db=mocked_answer.await_args.kwargs["db"],
        top_k=5,
    )


def test_chat_rejects_empty_message(client):
    response = client.post(
        "/api/v1/chat",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_chat_rejects_message_over_10000_characters(client):
    response = client.post(
        "/api/v1/chat",
        json={"message": "a" * 10001},
    )

    assert response.status_code == 422


def test_chat_rejects_unsupported_provider(client, monkeypatch):
    settings = SimpleNamespace(
        llm_provider="unsupported",
        groq_model="test-model",
        gemini_model="test-model",
    )
    monkeypatch.setattr(chat_api, "get_settings", lambda: settings)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Test question"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI service configuration or availability error."
    )


def test_chat_handles_runtime_error(client, monkeypatch):
    mock_groq_settings(monkeypatch)

    mocked_answer = AsyncMock(
        side_effect=RuntimeError("Internal provider failure")
    )
    monkeypatch.setattr(chat_api, "answer_question", mocked_answer)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Test question"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI service configuration or availability error."
    )


def test_chat_handles_unexpected_error(client, monkeypatch):
    mock_groq_settings(monkeypatch)

    mocked_answer = AsyncMock(
        side_effect=Exception("Sensitive internal error")
    )
    monkeypatch.setattr(chat_api, "answer_question", mocked_answer)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Test question"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "AI request failed. Check server logs."
    )
    assert "Sensitive internal error" not in response.text
