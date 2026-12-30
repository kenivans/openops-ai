import hashlib
import os
import secrets
import threading
import time
from typing import ClassVar

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Protect execution endpoints with API keys and fixed-window limits."""

    PROTECTED_PATHS: ClassVar[set[str]] = {"/v1/chat", "/v1/route"}
    _buckets: ClassVar[dict[str, tuple[int, int]]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @staticmethod
    def _positive_int(name: str, default: int, maximum: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            value = default
        return max(1, min(value, maximum))

    async def dispatch(self, request, call_next):
        if request.url.path not in self.PROTECTED_PATHS:
            return await call_next(request)

        # CORS preflight does not execute the protected endpoint.
        if request.method == "OPTIONS":
            return await call_next(request)

        configured = os.getenv("OPENOPS_API_KEYS", "").strip()
        keys = [key.strip() for key in configured.split(",") if key.strip()]

        supplied = request.headers.get("X-API-Key", "").strip()
        if not supplied:
            authorization = request.headers.get("Authorization", "")
            scheme, separator, token = authorization.partition(" ")
            if separator and scheme.lower() == "bearer":
                supplied = token.strip()

        if not keys:
            production = os.getenv("OPENOPS_ENV", "").lower() == "production"
            required = os.getenv("OPENOPS_REQUIRE_API_KEY", "").lower() in {
                "1", "true", "yes"
            }
            if production or required:
                return JSONResponse(
                    {"detail": "API authentication is not configured."},
                    status_code=503,
                )
        else:
            valid = any(
                secrets.compare_digest(
                    supplied.encode("utf-8"), expected.encode("utf-8")
                )
                for expected in keys
            ) if supplied else False

            if not valid:
                return JSONResponse(
                    {"detail": "Invalid or missing API key."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )

        # Hash the key; never retain raw credentials in memory.
        if supplied and keys:
            identity = "key:" + hashlib.sha256(
                supplied.encode("utf-8")
            ).hexdigest()
        else:
            client_host = request.client.host if request.client else "unknown"
            identity = "ip:" + client_host

        limit = self._positive_int(
            "OPENOPS_RATE_LIMIT_REQUESTS", 60, 100000
        )
        window = self._positive_int(
            "OPENOPS_RATE_LIMIT_WINDOW_SECONDS", 60, 86400
        )

        now = time.monotonic()
        window_start = int(now // window) * window

        with self._lock:
            if len(self._buckets) > 4096:
                type(self)._buckets = {
                    key: value
                    for key, value in self._buckets.items()
                    if value[0] == window_start
                }

            bucket_start, count = self._buckets.get(
                identity, (window_start, 0)
            )

            if bucket_start != window_start:
                bucket_start, count = window_start, 0

            if count >= limit:
                retry_after = max(1, int(window_start + window - now))
                return JSONResponse(
                    {"detail": "Rate limit exceeded. Please retry later."},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )

            self._buckets[identity] = (bucket_start, count + 1)

        return await call_next(request)
