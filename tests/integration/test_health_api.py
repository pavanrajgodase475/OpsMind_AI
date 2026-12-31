
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from backend.main import app


client = TestClient(app)


def test_readiness_returns_200_when_database_is_available(
    monkeypatch,
):
    mock_connection = MagicMock()
    mock_connection.__enter__.return_value = mock_connection

    monkeypatch.setattr(
        "backend.main.engine.connect",
        lambda: mock_connection,
    )

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "application": "OpsMind AI",
        "database": "connected",
    }

    mock_connection.execute.assert_called_once()
    mock_connection.__exit__.assert_called_once()


def test_readiness_returns_503_when_database_is_unavailable(
    monkeypatch,
):
    def failed_connection():
        raise SQLAlchemyError("Database unavailable")

    monkeypatch.setattr(
        "backend.main.engine.connect",
        failed_connection,
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "application": "OpsMind AI",
        "database": "unavailable",
    }
