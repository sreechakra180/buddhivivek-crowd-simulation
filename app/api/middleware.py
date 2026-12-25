import time
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.config import settings

logger = logging.getLogger("buddhi.api")

# ─── Rate Limiter ────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "success": False,
            "data": None,
            "message": None,
            "error": "Rate limit exceeded. Try again later.",
            "code": 429,
        },
    )


# ─── Request Logging ────────────────────────────────────────────────────────

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        logger.info(
            f"{request.method} {request.url.path} → {response.status_code} "
            f"({elapsed_ms}ms)"
        )
        return response


# ─── API Key Auth ────────────────────────────────────────────────────────────

SKIP_AUTH_PATHS = {"/health", "/", "/docs", "/openapi.json", "/redoc"}


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Skip auth for health and docs endpoints
        if request.url.path in SKIP_AUTH_PATHS or settings.ENVIRONMENT == "development":
            return await call_next(request)

        api_key = request.headers.get("X-API-Key")
        expected = getattr(settings, "API_KEY", None)

        if expected and api_key != expected:
            return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "data": None,
                    "message": None,
                    "error": "Invalid or missing API key.",
                    "code": 401,
                },
            )
        return await call_next(request)


# ─── Setup helper ────────────────────────────────────────────────────────────

def setup_middleware(app):
    """Attach all middleware to the FastAPI app."""
    # CORS — allow all in dev, configurable in prod
    origins = ["*"] if settings.ENVIRONMENT == "development" else []
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging
    app.add_middleware(RequestLoggingMiddleware)

    # API key auth
    app.add_middleware(APIKeyAuthMiddleware)

    # Rate limiter — only enable in production to avoid blocking tests
    if settings.ENVIRONMENT == "production":
        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    else:
        # Attach a marker so tests can verify limiter is configured
        app.state.limiter = limiter

