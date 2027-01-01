from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.database.connection import get_db
from backend.core.security import get_current_user
from backend.api import auth as auth_api


def make_user():
    return SimpleNamespace(
        id=1,
        email="user@test.com",
        full_name="Test User",
        role="user",
        is_active=True,
        created_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def client():
    def override_get_db():
        yield object()

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous_overrides)


def test_register_success(client, monkeypatch):
    user = make_user()

    monkeypatch.setattr(
        auth_api,
        "register_user",
        lambda **kwargs: user,
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "user@test.com",
            "full_name": "Test User",
            "password": "SecurePassword123",
        },
    )

    assert response.status_code == 201
    assert response.json()["email"] == "user@test.com"
    assert response.json()["role"] == "user"
    assert "hashed_password" not in response.json()


def test_register_rejects_duplicate_email(client, monkeypatch):
    def duplicate_user(**kwargs):
        raise ValueError(
            "An account with this email already exists."
        )

    monkeypatch.setattr(
        auth_api,
        "register_user",
        duplicate_user,
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "user@test.com",
            "full_name": "Test User",
            "password": "SecurePassword123",
        },
    )

    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


def test_login_success(client, monkeypatch):
    user = make_user()

    monkeypatch.setattr(
        auth_api,
        "authenticate_user",
        lambda **kwargs: user,
    )

    monkeypatch.setattr(
        auth_api,
        "create_access_token",
        lambda subject: "test.jwt.token",
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "user@test.com",
            "password": "SecurePassword123",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["access_token"] == "test.jwt.token"
    assert data["token_type"] == "bearer"
    assert data["expires_in"] == 1800
    assert data["user"]["email"] == "user@test.com"


def test_login_rejects_invalid_credentials(client, monkeypatch):
    monkeypatch.setattr(
        auth_api,
        "authenticate_user",
        lambda **kwargs: None,
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "user@test.com",
            "password": "WrongPassword123",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Incorrect email or password."
    )


def test_get_me_returns_authenticated_user(client):
    user = make_user()

    app.dependency_overrides[get_current_user] = lambda: user

    response = client.get("/api/v1/auth/me")

    assert response.status_code == 200
    assert response.json()["id"] == 1
    assert response.json()["email"] == "user@test.com"
    assert response.json()["role"] == "user"


def test_get_me_rejects_unauthenticated_request(client):
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Could not validate credentials."
    )