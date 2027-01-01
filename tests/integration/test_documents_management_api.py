from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.database.connection import get_db
from backend.core.security import get_current_user
from backend.database.models import Document, DocumentChunk
from backend.api import documents as documents_api

@pytest.fixture
def client():
    def override_get_db():
        yield object()

    test_user = SimpleNamespace(
        id=1,
        email="user@test.com",
        full_name="Test User",
        role="admin",
        is_active=True,
    )

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: test_user

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous_overrides)

def make_document(
    document_id=1,
    filename="operations.pdf",
    file_path="",
    chunks=None,
):
    return SimpleNamespace(
        id=document_id,
        filename=filename,
        file_type="pdf",
        file_path=file_path,
        status="completed",
        uploaded_at=datetime(
            2026, 12, 30, 10, 0, tzinfo=timezone.utc
        ),
        chunks=chunks or [],
    )


class FakeQuery:
    def __init__(self, result=None, count=0):
        self.result = result
        self.count_value = count

    def order_by(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def all(self):
        return self.result or []

    def first(self):
        return self.result

    def count(self):
        return self.count_value


class FakeDatabase:
    def __init__(self, document=None, documents=None, chunk_count=0):
        self.document = document
        self.documents = documents or []
        self.chunk_count = chunk_count
        self.deleted = None
        self.committed = False
        self.rolled_back = False

    def query(self, model):
        if model is Document:
            if self.documents:
                return FakeQuery(result=self.documents)

            return FakeQuery(result=self.document)

        if model is DocumentChunk:
            return FakeQuery(count=self.chunk_count)

        raise AssertionError(f"Unexpected model: {model}")

    def delete(self, document):
        self.deleted = document

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def test_list_documents(client, monkeypatch):
    documents = [
        make_document(1, "operations.pdf"),
        make_document(2, "finance.docx"),
    ]
    fake_db = FakeDatabase(documents=documents)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.get("/api/v1/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert len(data["documents"]) == 2
    assert data["documents"][0]["filename"] == "operations.pdf"
    assert data["documents"][1]["filename"] == "finance.docx"


def test_get_document_details(client):
    document = make_document(
        document_id=10,
        filename="operations.pdf",
        chunks=[object(), object(), object()],
    )
    fake_db = FakeDatabase(document=document)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.get("/api/v1/documents/10")

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == 10
    assert data["filename"] == "operations.pdf"
    assert data["file_type"] == "pdf"
    assert data["status"] == "completed"
    assert data["total_chunks"] == 3


def test_get_document_returns_404_when_missing(client):
    fake_db = FakeDatabase(document=None)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.get("/api/v1/documents/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_delete_document_success(
    client,
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    stored_file = upload_dir / "operations.pdf"
    stored_file.write_bytes(b"test document")

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIR",
        upload_dir,
    )

    document = make_document(
        document_id=20,
        filename="operations.pdf",
        file_path=str(stored_file),
    )
    fake_db = FakeDatabase(
        document=document,
        chunk_count=4,
    )

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.delete("/api/v1/documents/20")

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == 20
    assert data["filename"] == "operations.pdf"
    assert data["deleted_chunks"] == 4
    assert "deleted successfully" in data["message"]

    assert fake_db.deleted is document
    assert fake_db.committed is True
    assert fake_db.rolled_back is False
    assert not stored_file.exists()


def test_delete_document_returns_404_when_missing(client):
    fake_db = FakeDatabase(document=None)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.delete("/api/v1/documents/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_delete_document_rejects_path_outside_upload_directory(
    client,
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    outside_file = tmp_path / "outside.pdf"
    outside_file.write_bytes(b"protected file")

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIR",
        upload_dir,
    )

    document = make_document(
        document_id=30,
        filename="outside.pdf",
        file_path=str(outside_file),
    )
    fake_db = FakeDatabase(document=document)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.delete("/api/v1/documents/30")

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Stored file is outside the permitted upload directory."
    )

    assert outside_file.exists()
    assert fake_db.deleted is None
    assert fake_db.committed is False


def test_delete_document_rolls_back_on_database_failure(
    client,
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    stored_file = upload_dir / "failure.pdf"
    stored_file.write_bytes(b"test document")

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIR",
        upload_dir,
    )

    document = make_document(
        document_id=40,
        filename="failure.pdf",
        file_path=str(stored_file),
    )

    class FailingDatabase(FakeDatabase):
        def commit(self):
            raise RuntimeError("Database commit failed")

    fake_db = FailingDatabase(document=document)

    def override_get_db():
        yield fake_db

    app.dependency_overrides[get_db] = override_get_db

    response = client.delete("/api/v1/documents/40")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document deletion failed. Check server logs."
    )

    assert fake_db.rolled_back is True
    assert stored_file.exists()
