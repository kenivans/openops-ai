import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from openops.main import app
from openops.security import APIKeyAuthMiddleware


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(APIKeyAuthMiddleware)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.options("/v1/chat")
    async def chat_options():
        return {"options": "ok"}

    @app.post("/v1/chat")
    async def chat():
        return {"result": "ok"}

    @app.post("/v1/route")
    async def route():
        return {"route": "ok"}

    return TestClient(app)


def test_valid_api_key_is_accepted(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")
    response = client.post("/v1/chat", headers={"X-API-Key": "test-secret"})
    assert response.status_code == 200


def test_missing_api_key_is_rejected(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")
    assert client.post("/v1/chat").status_code == 401


def test_invalid_api_key_is_rejected(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")
    response = client.post("/v1/chat", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_bearer_api_key_is_accepted(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")
    response = client.post(
        "/v1/route",
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 200


def test_health_remains_public(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")
    assert client.get("/health").status_code == 200


def test_production_without_key_configuration_fails_closed(client, monkeypatch):
    monkeypatch.delenv("OPENOPS_API_KEYS", raising=False)
    monkeypatch.setenv("OPENOPS_ENV", "production")
    assert client.post("/v1/chat").status_code == 503


def test_development_without_keys_remains_usable(client, monkeypatch):
    monkeypatch.delenv("OPENOPS_API_KEYS", raising=False)
    monkeypatch.delenv("OPENOPS_ENV", raising=False)
    monkeypatch.delenv("OPENOPS_REQUIRE_API_KEY", raising=False)
    assert client.post("/v1/chat").status_code == 200

def test_real_app_health_is_public(monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "integration-secret")
    with TestClient(app) as real_client:
        response = real_client.get("/health")
    assert response.status_code == 200


def test_real_app_route_rejects_missing_key(monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "integration-secret")
    with TestClient(app) as real_client:
        response = real_client.post(
            "/v1/route",
            json={"prompt": "Analyze AI architecture."},
        )
    assert response.status_code == 401


def test_real_app_route_accepts_valid_key(monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "integration-secret")
    with TestClient(app) as real_client:
        response = real_client.post(
            "/v1/route",
            headers={"X-API-Key": "integration-secret"},
            json={"prompt": "Analyze AI architecture."},
        )
    assert response.status_code == 200


def test_real_app_chat_rejects_missing_key(monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "integration-secret")
    with TestClient(app) as real_client:
        response = real_client.post(
            "/v1/chat",
            json={"prompt": "Explain artificial intelligence."},
        )
    assert response.status_code == 401


def test_options_preflight_bypasses_api_key_auth(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "preflight-secret")
    response = client.options("/v1/chat")
    assert response.status_code == 200


def test_rate_limit_rejects_excess_requests(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "rate-limit-test-secret")
    monkeypatch.setenv("OPENOPS_RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("OPENOPS_RATE_LIMIT_WINDOW_SECONDS", "60")

    headers = {"X-API-Key": "rate-limit-test-secret"}
    assert client.post("/v1/chat", headers=headers).status_code == 200
    assert client.post("/v1/chat", headers=headers).status_code == 200

    response = client.post("/v1/chat", headers=headers)
    assert response.status_code == 429
    assert "Retry-After" in response.headers

def test_cors_preflight_allows_configured_origin():
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://example.com"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @app.post("/v1/chat")
    async def chat():
        return {"result": "ok"}

    with TestClient(app) as test_client:
        response = test_client.options(
            "/v1/chat",
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-api-key",
            },
        )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://example.com"
    assert "POST" in response.headers.get("access-control-allow-methods", "")
    assert "x-api-key" in response.headers.get("access-control-allow-headers", "").lower()


def test_non_ascii_key_is_rejected_cleanly(client, monkeypatch):
    monkeypatch.setenv("OPENOPS_API_KEYS", "test-secret")

    response = client.post(
        "/v1/chat", headers={"X-API-Key": "\u00e9".encode("latin-1")}
    )

    assert response.status_code == 401


def test_home_page_reports_service():
    with TestClient(app) as test_client:
        response = test_client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"
