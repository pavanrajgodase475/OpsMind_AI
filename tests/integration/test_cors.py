from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_cors_allows_configured_frontend_origin():
    response = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,authorization",
        },
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )


def test_cors_rejects_unconfigured_frontend_origin():
    response = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "http://malicious.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400