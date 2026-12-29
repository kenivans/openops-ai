import asyncio
import os
import re
import time
from dataclasses import dataclass

import httpx


class ProviderError(Exception):
    """Safe provider error without credentials or raw response bodies."""


@dataclass
class ProviderResult:
    provider: str
    model: str
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


async def _post_json(url: str, headers: dict, payload: dict) -> tuple[dict, float]:
    timeout_seconds = _bounded_int(
        "OPENOPS_PROVIDER_TIMEOUT_SECONDS", 60, 1, 300
    )
    retries = _bounded_int("OPENOPS_PROVIDER_MAX_RETRIES", 2, 0, 5)
    retryable_statuses = {408, 409, 429, 500, 502, 503, 504}
    started = time.perf_counter()

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds)
        ) as client:
            for attempt in range(retries + 1):
                try:
                    response = await client.post(
                        url, headers=headers, json=payload
                    )

                    if (
                        response.status_code in retryable_statuses
                        and attempt < retries
                    ):
                        retry_after = response.headers.get("Retry-After")
                        try:
                            delay = min(max(float(retry_after), 0), 5)
                        except (TypeError, ValueError):
                            delay = min(0.5 * (2 ** attempt), 5)
                        await asyncio.sleep(delay)
                        continue

                    response.raise_for_status()
                    data = response.json()

                    if not isinstance(data, dict):
                        raise ProviderError(
                            "Provider returned an invalid response."
                        )

                    elapsed = round(
                        (time.perf_counter() - started) * 1000, 2
                    )
                    return data, elapsed

                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    message = f"Provider HTTP error (status {status})."

                    try:
                        body = exc.response.json()
                        error = body.get("error") if isinstance(body, dict) else None
                        detail = (
                            error.get("message") if isinstance(error, dict)
                            else error if isinstance(error, str)
                            else None
                        )

                        if isinstance(detail, str) and detail.strip():
                            detail = re.sub(
                                r"(?i)bearer\s+\S+",
                                "Bearer [REDACTED]",
                                detail,
                            )
                            detail = re.sub(
                                r"(?i)(api[_-]?key\s*[:=]\s*)\S+",
                                r"\1[REDACTED]",
                                detail,
                            )
                            detail = " ".join(detail.split())[:300]
                            message += f" Details: {detail}"
                    except (ValueError, TypeError):
                        pass

                    raise ProviderError(message) from None

                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt >= retries:
                        raise ProviderError(
                            "Provider request failed after retries."
                        ) from None

                    await asyncio.sleep(min(0.5 * (2 ** attempt), 5))

                except ValueError:
                    raise ProviderError(
                        "Provider returned invalid JSON."
                    ) from None

    except ProviderError:
        raise
    except httpx.HTTPError:
        raise ProviderError("Provider connection failed.") from None

    raise ProviderError("Provider request failed.")


def _token_count(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


async def ask_openai(prompt: str) -> ProviderResult:
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL")

    if not key or not model:
        raise ProviderError("OpenAI API key or model is not configured.")

    data, latency = await _post_json(
        "https://api.openai.com/v1/chat/completions",
        {"Authorization": f"Bearer {key}"},
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        },
    )

    try:
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty response")
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProviderError("OpenAI returned an unexpected response.") from None

    return ProviderResult(
        provider="openai",
        model=data.get("model") or model,
        text=text,
        input_tokens=_token_count(usage.get("prompt_tokens")),
        output_tokens=_token_count(usage.get("completion_tokens")),
        latency_ms=latency,
    )


async def ask_anthropic(prompt: str) -> ProviderResult:
    key = os.getenv("ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL")

    if not key or not model:
        raise ProviderError("Anthropic API key or model is not configured.")

    data, latency = await _post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        {
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        },
    )

    try:
        content = data["content"]
        text = "".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        )
        usage = data.get("usage") or {}
        if not text.strip():
            raise ValueError("Empty response")
    except (KeyError, TypeError, ValueError):
        raise ProviderError(
            "Anthropic returned an unexpected response."
        ) from None

    return ProviderResult(
        provider="anthropic",
        model=data.get("model") or model,
        text=text,
        input_tokens=_token_count(usage.get("input_tokens")),
        output_tokens=_token_count(usage.get("output_tokens")),
        latency_ms=latency,
    )


async def ask_groq(prompt: str) -> ProviderResult:
    key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    if not key or not model:
        raise ProviderError("Groq API key or model is not configured.")

    data, latency = await _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {"Authorization": f"Bearer {key}"},
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        },
    )

    try:
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty response")
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProviderError("Groq returned an unexpected response.") from None

    return ProviderResult(
        provider="groq",
        model=data.get("model") or model,
        text=text,
        input_tokens=_token_count(usage.get("prompt_tokens")),
        output_tokens=_token_count(usage.get("completion_tokens")),
        latency_ms=latency,
    )
