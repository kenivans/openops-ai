import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from openops import main

client = TestClient(main.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_route_endpoint_recommends_one_provider_for_simple_task():
    response = client.post(
        "/v1/route",
        json={"prompt": "Hello, explain AI."}
    )
    assert response.status_code == 200
    assert response.json()["suggested_providers"] == ["openai"]


def test_route_endpoint_recommends_two_providers_for_complex_task():
    response = client.post(
        "/v1/route",
        json={"prompt": "Analyze and compare two AI architectures."}
    )
    assert response.status_code == 200
    assert response.json()["suggested_providers"] == [
        "openai", "anthropic"
    ]


def test_simple_chat_uses_classifier_routing(monkeypatch):
    async def fake_openai(prompt):
        return "OpenAI test response."

    async def fake_anthropic(prompt):
        raise AssertionError("Anthropic should not be called for this task.")

    monkeypatch.setattr(main, "ask_openai", fake_openai)
    monkeypatch.setattr(main, "ask_anthropic", fake_anthropic)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Hello, explain AI."}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["route"]["executed_providers"] == ["openai"]
    assert data["selected_response"]["provider"] == "openai"


def test_complex_chat_uses_both_recommended_providers(monkeypatch):
    async def fake_openai(prompt):
        return "OpenAI test response."

    async def fake_anthropic(prompt):
        return "Anthropic test response."

    monkeypatch.setattr(main, "ask_openai", fake_openai)
    monkeypatch.setattr(main, "ask_anthropic", fake_anthropic)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Analyze and compare two AI architectures."}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["route"]["executed_providers"] == [
        "openai", "anthropic"
    ]
    assert len(data["all_responses"]) == 2


def test_compare_flag_uses_both_providers_for_simple_task(monkeypatch):
    async def fake_openai(prompt):
        return "OpenAI test response."

    async def fake_anthropic(prompt):
        return "Anthropic test response."

    monkeypatch.setattr(main, "ask_openai", fake_openai)
    monkeypatch.setattr(main, "ask_anthropic", fake_anthropic)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI.", "compare": True}
    )

    assert response.status_code == 200
    assert response.json()["route"]["executed_providers"] == [
        "openai", "anthropic"
    ]


def test_provider_failure_does_not_expose_exception_details(monkeypatch):
    async def fake_openai(prompt):
        raise RuntimeError("sensitive internal diagnostic")

    monkeypatch.setattr(main, "ask_openai", fake_openai)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI."}
    )

    assert response.status_code == 503
    assert "sensitive internal diagnostic" not in response.text
    assert response.json()["detail"]["errors"][0]["error"] == (
        "Provider request failed."
    )


def test_empty_evaluation_fails():
    result = main.evaluate_responses([])
    assert result["status"] == "failed"
    assert result["selected_index"] is None


def test_evaluation_selects_first_nonempty_response():
    result = main.evaluate_responses([
        "",
        "First usable response.",
        "Second usable response."
    ])
    assert result["status"] == "completed"
    assert result["selected_index"] == 1
    assert result["selection_method"] == "first_successful_response"
    assert "factual verification" in result["warning"]


def test_partial_provider_failure_preserves_successful_response(monkeypatch):
    async def fake_openai(prompt):
        return "OpenAI successful response."

    async def fake_anthropic(prompt):
        raise RuntimeError("Anthropic unavailable")

    monkeypatch.setattr(main, "ask_openai", fake_openai)
    monkeypatch.setattr(main, "ask_anthropic", fake_anthropic)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI.", "compare": True}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["selected_response"]["provider"] == "openai"
    assert len(data["all_responses"]) == 1
    assert data["errors"][0]["provider"] == "anthropic"


def test_empty_provider_response_returns_503(monkeypatch):
    async def fake_openai(prompt):
        return "   "

    monkeypatch.setattr(main, "ask_openai", fake_openai)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI."}
    )

    assert response.status_code == 503
    assert response.json()["detail"]["errors"][0]["error"] == (
        "Provider returned an empty response."
    )


def test_non_string_provider_text_fails_safely(monkeypatch):
    async def fake_openai(prompt):
        return main.ProviderResult(
            provider="openai",
            model="test-model",
            text=123,
            input_tokens=10,
            output_tokens=5,
            latency_ms=20.0,
        )

    monkeypatch.setattr(main, "ask_openai", fake_openai)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI."}
    )

    assert response.status_code == 503
    assert response.json()["detail"]["errors"][0]["error"] == (
        "Provider returned an invalid response."
    )


def test_invalid_prompt_lengths_are_rejected():
    too_short = client.post(
        "/v1/chat",
        json={"prompt": "A"}
    )
    too_long = client.post(
        "/v1/chat",
        json={"prompt": "A" * 12001}
    )

    assert too_short.status_code == 422
    assert too_long.status_code == 422

def test_chat_capacity_releases_slot_after_success(monkeypatch):
    monkeypatch.setattr(
        main, "_request_slots", threading.BoundedSemaphore(1)
    )

    async def fake_openai(prompt):
        return "Successful test response."

    monkeypatch.setattr(main, "ask_openai", fake_openai)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI."}
    )

    assert response.status_code == 200

    available = main._request_slots.acquire(blocking=False)
    assert available
    if available:
        main._request_slots.release()


def test_chat_capacity_releases_slot_after_provider_failure(monkeypatch):
    monkeypatch.setattr(
        main, "_request_slots", threading.BoundedSemaphore(1)
    )

    async def failing_openai(prompt):
        raise RuntimeError("Test provider failure")

    monkeypatch.setattr(main, "ask_openai", failing_openai)

    response = client.post(
        "/v1/chat",
        json={"prompt": "Explain AI."}
    )

    assert response.status_code == 503

    available = main._request_slots.acquire(blocking=False)
    assert available
    if available:
        main._request_slots.release()


def test_chat_rejects_request_when_capacity_is_full(monkeypatch):
    monkeypatch.setattr(
        main, "_request_slots", threading.BoundedSemaphore(1)
    )

    async def unexpected_openai_call(prompt):
        raise AssertionError("Provider must not be called.")

    monkeypatch.setattr(main, "ask_openai", unexpected_openai_call)

    acquired = main._request_slots.acquire(blocking=False)
    assert acquired

    try:
        response = client.post(
            "/v1/chat",
            json={"prompt": "Explain AI."}
        )
    finally:
        main._request_slots.release()

    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert response.json()["detail"] == (
        "Service is busy. Please retry shortly."
    )

def test_provider_capacity_reserves_multiple_slots_atomically():
    capacity = main._ProviderCapacity(2)

    assert capacity.try_acquire(2) is True
    assert capacity.available == 0

    assert capacity.try_acquire(1) is False
    assert capacity.available == 0

    capacity.release(2)
    assert capacity.available == 2


def test_provider_capacity_rejects_partial_reservation():
    capacity = main._ProviderCapacity(2)

    assert capacity.try_acquire(1) is True
    assert capacity.try_acquire(2) is False
    assert capacity.available == 1

    capacity.release(1)
    assert capacity.available == 2


def test_provider_capacity_rejects_invalid_reservation_counts():
    capacity = main._ProviderCapacity(2)

    assert capacity.try_acquire(0) is False
    assert capacity.try_acquire(-1) is False
    assert capacity.try_acquire(3) is False
    assert capacity.available == 2


def test_provider_capacity_rejects_excessive_release():
    capacity = main._ProviderCapacity(2)

    with pytest.raises(RuntimeError):
        capacity.release(1)

    assert capacity.available == 2

@pytest.mark.asyncio
async def test_provider_capacity_releases_slots_after_cancellation(monkeypatch):
    capacity = main._ProviderCapacity(1)
    monkeypatch.setattr(main, "_provider_capacity", capacity)

    started = asyncio.Event()

    async def waiting_provider(prompt):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(
        main._run_provider_calls(
            ["openai"],
            {"openai": waiting_provider},
            "Test prompt"
        )
    )

    await started.wait()
    assert capacity.available == 0

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert capacity.available == 1
