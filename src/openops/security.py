import os
import secrets
from typing import ClassVar

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Protect OpenOPS execution endpoints with configured API keys."""

    PROTECTED_PATHS: ClassVar[set[str]] = {"/v1/chat", "/v1/route"}

    async def dispatch(self, request, call_next):
        if request.url.path not in self.PROTECTED_PATHS:
            return await call_next(request)

        configured = os.getenv("OPENOPS_API_KEYS", "").strip()
        keys = [key.strip() for key in configured.split(",") if key.strip()]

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

            return await call_next(request)

        supplied = request.headers.get("X-API-Key", "").strip()

        if not supplied:
            authorization = request.headers.get("Authorization", "")
            scheme, separator, token = authorization.partition(" ")
            if separator and scheme.lower() == "bearer":
                supplied = token.strip()

        valid = any(
            secrets.compare_digest(supplied, expected)
            for expected in keys
        ) if supplied else False

        if not valid:
            return JSONResponse(
                {"detail": "Invalid or missing API key."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        return await call_next(request)
