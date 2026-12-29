import asyncio
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from openops.core import classify_task, evaluate_responses
from openops.providers import ProviderError, ProviderResult, ask_groq
from openops.security import APIKeyAuthMiddleware

load_dotenv()

_production = os.getenv("OPENOPS_ENV", "").lower() == "production"

app = FastAPI(
    title="OpenOps AI",
    description="Multi-model AI orchestration API",
    version="0.1.0",
    docs_url=None if _production else "/docs",
    redoc_url=None if _production else "/redoc",
    openapi_url=None if _production else "/openapi.json",
)

_allowed_hosts = [
    item.strip()
    for item in os.getenv("OPENOPS_ALLOWED_HOSTS", "").split(",")
    if item.strip()
]
if _allowed_hosts:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=_allowed_hosts,
    )

_cors_origins = [
    item.strip()
    for item in os.getenv("OPENOPS_CORS_ORIGINS", "").split(",")
    if item.strip()
]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

app.add_middleware(APIKeyAuthMiddleware)

_DASHBOARD_FILE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def dashboard():
    if not _DASHBOARD_FILE.is_file():
        raise HTTPException(status_code=503, detail="Dashboard file is unavailable.")
    return FileResponse(_DASHBOARD_FILE, media_type="text/html")


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=2, max_length=12000)
    compare: bool = False
def _request_limit() -> int:
    try:
        value = int(os.getenv("OPENOPS_MAX_REQUESTS", "10"))
    except (TypeError, ValueError):
        value = 10
    return max(1, min(value, 1000))


_request_slots = threading.BoundedSemaphore(_request_limit())


def _parallel_model_limit() -> int:
    try:
        value = int(os.getenv("OPENOPS_MAX_PARALLEL_MODELS", "2"))
    except (TypeError, ValueError):
        value = 2
    return max(1, min(value, 100))


class _ProviderCapacity:
    """Atomically reserves provider-call capacity within this process."""

    def __init__(self, limit: int):
        self.limit = limit
        self.available = limit
        self._lock = threading.Lock()

    def try_acquire(self, count: int) -> bool:
        if count < 1 or count > self.limit:
            return False

        with self._lock:
            if count > self.available:
                return False
            self.available -= count
            return True

    def release(self, count: int) -> None:
        with self._lock:
            if count < 1 or self.available + count > self.limit:
                raise RuntimeError("Invalid provider capacity release.")
            self.available += count


_provider_capacity = _ProviderCapacity(_parallel_model_limit())


async def require_chat_capacity():
    if not _request_slots.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="Service is busy. Please retry shortly.",
            headers={"Retry-After": "1"},
        )
    try:
        yield True
    finally:
        _request_slots.release()


async def _run_provider_calls(provider_names, provider_functions, prompt):
    required_slots = len(provider_names)

    if not _provider_capacity.try_acquire(required_slots):
        raise HTTPException(
            status_code=503,
            detail="Provider capacity is busy. Please retry shortly.",
            headers={"Retry-After": "1"},
        )

    try:
        tasks = [
            provider_functions[name](prompt)
            for name in provider_names
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        _provider_capacity.release(required_slots)


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "openops-ai"}


@app.post("/v1/route")
async def route(request: ChatRequest):
    result = classify_task(request.prompt)
    return {
        "task_type": result.task_type,
        "complexity": result.complexity,
        "suggested_providers": result.providers,
    }


@app.post("/v1/chat")
async def chat(request: ChatRequest, _capacity: bool = Depends(require_chat_capacity)):
    route_result = classify_task(request.prompt)

    # Groq is the only active provider. The compare flag cannot trigger
    # paid OpenAI or Anthropic calls.
    provider_names = ["groq"]

    provider_functions = {
        "groq": ask_groq,
    }

    started = time.perf_counter()
    results = await _run_provider_calls(
        provider_names,
        provider_functions,
        request.prompt,
    )
    elapsed = round((time.perf_counter() - started) * 1000, 2)

    responses = []
    errors = []

    for name, result in zip(provider_names, results):
        if isinstance(result, Exception):
            safe_error = (
                str(result)
                if isinstance(result, ProviderError)
                else "Provider request failed."
            )
            errors.append({
                "provider": name,
                "error": safe_error,
            })
            continue

        if isinstance(result, ProviderResult):
            text = result.text
            metadata = {
                "model": result.model,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_ms": result.latency_ms,
            }
        elif isinstance(result, str):
            # Compatibility with existing tests and simple provider adapters.
            text = result
            metadata = {
                "model": None,
                "input_tokens": None,
                "output_tokens": None,
                "latency_ms": None,
            }
        else:
            errors.append({
                "provider": name,
                "error": "Provider returned an invalid response.",
            })
            continue

        if not isinstance(text, str):
            errors.append({
                "provider": name,
                "error": "Provider returned an invalid response.",
            })
            continue

        if not text.strip():
            errors.append({
                "provider": name,
                "error": "Provider returned an empty response.",
            })
            continue

        responses.append({
            "provider": name,
            "text": text,
            **metadata,
            "cost": {
                "status": "unavailable",
                "amount": None,
                "currency": None,
                "reason": "No verified pricing table is configured.",
            },
        })

    if not responses:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "No configured provider returned a usable response.",
                "errors": errors,
            },
        )

    evaluation = evaluate_responses(
        [item["text"] for item in responses]
    )
    selected = responses[evaluation["selected_index"]]

    return {
        "route": {
            "task_type": route_result.task_type,
            "complexity": route_result.complexity,
            "suggested_providers": route_result.providers,
            "executed_providers": [
                item["provider"] for item in responses
            ],
        },
        "selected_response": selected,
        "all_responses": responses,
        "evaluation": evaluation,
        "errors": errors,
        "latency_ms": elapsed,
        "verification": {
            "status": "not_performed",
            "reason": "Independent evidence verification is not implemented.",
        },
    }
