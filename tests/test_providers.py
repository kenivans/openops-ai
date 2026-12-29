import pytest

from openops import providers
from openops.providers import ProviderError


@pytest.mark.asyncio
async def test_openai_result_includes_model_and_token_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    async def fake_post_json(url, headers, payload):
        assert payload["model"] == "test-model"
        assert headers["Authorization"] == "Bearer test-key"
        return {
            "model": "returned-model",
            "choices": [
                {"message": {"content": "Hello from OpenAI."}}
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 8,
            },
        }, 42.5

    monkeypatch.setattr(providers, "_post_json", fake_post_json)

    result = await providers.ask_openai("Hello")

    assert result.provider == "openai"
    assert result.model == "returned-model"
    assert result.text == "Hello from OpenAI."
    assert result.input_tokens == 12
    assert result.output_tokens == 8
    assert result.latency_ms == 42.5


@pytest.mark.asyncio
async def test_anthropic_result_includes_model_and_token_usage(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")

    async def fake_post_json(url, headers, payload):
        return {
            "model": "returned-model",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "from Anthropic."},
            ],
            "usage": {
                "input_tokens": 15,
                "output_tokens": 9,
            },
        }, 55.0

    monkeypatch.setattr(providers, "_post_json", fake_post_json)

    result = await providers.ask_anthropic("Hello")

    assert result.provider == "anthropic"
    assert result.model == "returned-model"
    assert result.text == "Hello from Anthropic."
    assert result.input_tokens == 15
    assert result.output_tokens == 9
    assert result.latency_ms == 55.0


@pytest.mark.asyncio
async def test_missing_provider_credentials_fail_safely(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    with pytest.raises(ProviderError, match="not configured"):
        await providers.ask_openai("Hello")


@pytest.mark.asyncio
async def test_invalid_openai_response_fails_safely(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    async def fake_post_json(url, headers, payload):
        return {"unexpected": "structure"}, 10.0

    monkeypatch.setattr(providers, "_post_json", fake_post_json)

    with pytest.raises(ProviderError, match="unexpected response"):
        await providers.ask_openai("Hello")

@pytest.mark.asyncio
async def test_transient_http_error_is_retried(monkeypatch):
    import httpx

    monkeypatch.setenv("OPENOPS_PROVIDER_MAX_RETRIES", "1")
    attempts = {"count": 0}

    def handler(request):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"result": "success"})

    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)

    def mock_client(**kwargs):
        return original_client(transport=transport, **kwargs)

    monkeypatch.setattr(providers.httpx, "AsyncClient", mock_client)

    data, latency = await providers._post_json(
        "https://test.invalid", {}, {}
    )

    assert data["result"] == "success"
    assert attempts["count"] == 2
    assert latency >= 0


@pytest.mark.asyncio
async def test_authentication_error_is_not_retried(monkeypatch):
    import httpx

    monkeypatch.setenv("OPENOPS_PROVIDER_MAX_RETRIES", "2")
    attempts = {"count": 0}

    def handler(request):
        attempts["count"] += 1
        return httpx.Response(401)

    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)

    def mock_client(**kwargs):
        return original_client(transport=transport, **kwargs)

    monkeypatch.setattr(providers.httpx, "AsyncClient", mock_client)

    with pytest.raises(ProviderError, match="status 401"):
        await providers._post_json(
            "https://test.invalid", {}, {}
        )

    assert attempts["count"] == 1


@pytest.mark.asyncio
async def test_groq_result_includes_model_and_token_usage(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "test-groq-model")

    async def fake_post_json(url, headers, payload):
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-groq-key"
        assert payload["model"] == "test-groq-model"
        return {
            "model": "returned-groq-model",
            "choices": [
                {"message": {"content": "Hello from Groq."}}
            ],
            "usage": {
                "prompt_tokens": 14,
                "completion_tokens": 9,
            },
        }, 31.5

    monkeypatch.setattr(providers, "_post_json", fake_post_json)
    result = await providers.ask_groq("Hello")

    assert result.provider == "groq"
    assert result.model == "returned-groq-model"
    assert result.text == "Hello from Groq."
    assert result.input_tokens == 14
    assert result.output_tokens == 9
    assert result.latency_ms == 31.5


@pytest.mark.asyncio
async def test_missing_groq_credentials_fail_safely(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    with pytest.raises(ProviderError, match="not configured"):
        await providers.ask_groq("Hello")
