from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.database.connection import get_db
from backend.core.security import get_current_user
from backend.api import documents as documents_api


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


@pytest.fixture
def temporary_upload_dir(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(documents_api, "UPLOAD_DIR", upload_dir)
    return upload_dir


def test_upload_valid_pdf(client, temporary_upload_dir, monkeypatch):
    def mock_ingestion(file_path, db):
        assert temporary_upload_dir in Path(file_path).parents
        assert Path(file_path).is_file()

        return {
            "document_id": 101,
            "filename": Path(file_path).name,
            "total_chunks": 5,
            "status": "completed",
        }

    monkeypatch.setattr(
        documents_api,
        "ingest_document",
        mock_ingestion,
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "operations.pdf",
                b"%PDF-1.4 test document content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == (
        "Document uploaded and processed successfully."
    )
    assert data["document_id"] == 101
    assert data["total_chunks"] == 5
    assert data["status"] == "completed"

    assert len(list(temporary_upload_dir.iterdir())) == 1


def test_upload_valid_docx(client, temporary_upload_dir, monkeypatch):
    monkeypatch.setattr(
        documents_api,
        "ingest_document",
        lambda file_path, db: {
            "document_id": 102,
            "filename": Path(file_path).name,
            "total_chunks": 3,
            "status": "completed",
        },
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "operations.docx",
                b"test docx content",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == 102


def test_upload_rejects_unsupported_extension(
    client,
    temporary_upload_dir,
):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "malicious.exe",
                b"test content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF and DOCX files are supported."
    )
    assert not temporary_upload_dir.exists()


def test_upload_rejects_empty_file(
    client,
    temporary_upload_dir,
):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."
    assert list(temporary_upload_dir.iterdir()) == []


def test_upload_rejects_file_over_10mb(
    client,
    temporary_upload_dir,
):
    oversized_content = b"a" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "large.pdf",
                oversized_content,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "File exceeds the 10 MB upload limit."
    )
    assert list(temporary_upload_dir.iterdir()) == []


def test_upload_rejects_duplicate_document(
    client,
    temporary_upload_dir,
    monkeypatch,
):
    def mock_ingestion(file_path, db):
        raise ValueError(
            "Duplicate document detected. Existing document ID: 12"
        )

    monkeypatch.setattr(
        documents_api,
        "ingest_document",
        mock_ingestion,
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "duplicate.pdf",
                b"duplicate document content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 409
    assert "Duplicate document detected" in response.json()["detail"]
    assert list(temporary_upload_dir.iterdir()) == []


def test_upload_handles_ingestion_failure(
    client,
    temporary_upload_dir,
    monkeypatch,
):
    def mock_ingestion(file_path, db):
        raise RuntimeError("Internal ingestion failure")

    monkeypatch.setattr(
        documents_api,
        "ingest_document",
        mock_ingestion,
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "failure.pdf",
                b"valid-looking document content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document processing failed. Check server logs."
    )
    assert "Internal ingestion failure" not in response.text
    assert list(temporary_upload_dir.iterdir()) == []
