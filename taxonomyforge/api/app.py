"""The ASGI application: transport concerns only.

Everything in this file is about *getting a request to the mediator and a reply
back out*. Ordering matters and is deliberate:

    correlation id  -> so every log line for a request is joinable
    rate limit      -> reject cheaply, before any work is done
    graphql / ops   -> the actual handlers

The ops endpoints (`/health`, `/ready`, `/metrics`) are plain HTTP rather than
GraphQL fields, because a Kubernetes probe and a Prometheus scraper cannot POST a
query, and because they must keep working when the graph does not. `/health` is
liveness (is the process up), `/ready` is readiness (is it wired) - conflating
them makes Kubernetes restart a pod that was merely waiting on a dependency.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST
from strawberry.fastapi import GraphQLRouter

from ..container import Container, build_container
from ..domain.errors import DomainError
from ..observability.logging import correlation_scope, get_logger
from ..resilience import RateLimiter
from .context import Context
from .schema import schema

_log = get_logger(__name__)

CORRELATION_HEADER = "X-Correlation-ID"
EXEMPT_PATHS = frozenset({"/health", "/ready", "/metrics"})

# A domain error is a *client* problem unless it explicitly is not. Mapping codes
# here (rather than raising HTTPException in the service) keeps HTTP out of the
# application layer entirely.
STATUS_BY_CODE = {
    "VALIDATION_ERROR": 400,
    "OVERRIDE_CONFLICT": 409,
    "TENANT_NOT_FOUND": 404,
    "TAXONOMY_NOT_FOUND": 404,
    "VERSION_NOT_FOUND": 404,
    "NOT_ENOUGH_DATA": 422,
    "QUALITY_GATE_FAILED": 422,
    "CONVERGENCE_FAILED": 500,
    "BUDGET_EXCEEDED": 429,
    "RATE_LIMITED": 429,
    "LABEL_UNAVAILABLE": 503,
    "UPSTREAM_UNAVAILABLE": 503,
    "CIRCUIT_OPEN": 503,
    "BULKHEAD_FULL": 503,
    "TIMEOUT": 504,
}


def create_app(container: Container | None = None, *, bootstrap: bool = False) -> FastAPI:
    """Build the ASGI app around an already-wired container.

    The container is a parameter so tests can inject fakes without patching
    module globals, and so a single process can host more than one instance.
    """
    resolved = container or build_container()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if bootstrap:
            try:
                await resolved.bootstrap_demo()
            except Exception as exc:  # noqa: BLE001 - demo data must never block startup
                _log.warning("demo bootstrap failed", extra={"error": str(exc)})
        _log.info("api started", extra=resolved.describe())
        try:
            yield
        finally:
            await resolved.aclose()
            _log.info("api stopped")

    app = FastAPI(
        title="TaxonomyForge",
        version="0.1.0",
        description="Adaptive taxonomy induction over unstructured customer feedback.",
        lifespan=lifespan,
    )
    app.state.container = resolved

    limiter = RateLimiter(
        capacity=resolved.settings.api_rate_limit_burst,
        refill_per_second=resolved.settings.api_rate_limit_per_second,
    )

    @app.middleware("http")
    async def correlate(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        incoming = request.headers.get(CORRELATION_HEADER)
        with correlation_scope(incoming) as cid:
            started = time.perf_counter()
            response = await call_next(request)
            response.headers[CORRELATION_HEADER] = cid
            if request.url.path not in EXEMPT_PATHS:
                _log.info(
                    "http request",
                    extra={
                        "path": request.url.path,
                        "method": request.method,
                        "status": response.status_code,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    },
                )
            return response

    @app.middleware("http")
    async def throttle(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.url.path in EXEMPT_PATHS:
            # Never throttle probes: a rate-limited /health looks like a dead pod
            # and gets the process killed exactly when it is busiest.
            return await call_next(request)
        if not await limiter.allow():
            resolved.metrics.rate_limited.labels(operation="http").inc()
            return JSONResponse(
                status_code=429,
                content={"error": "rate limited", "code": "RATE_LIMITED", "retryable": True},
                headers={"Retry-After": "1"},
            )
        return await call_next(request)

    @app.exception_handler(DomainError)
    async def domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=STATUS_BY_CODE.get(exc.code, 400), content=exc.as_dict())

    @app.get("/health", include_in_schema=False)
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": resolved.settings.service_name}

    @app.get("/ready", include_in_schema=False)
    async def ready() -> JSONResponse:
        handlers = len(resolved.mediator.registered())
        ok = handlers > 0
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ready" if ok else "not-ready", "handlers": handlers},
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(content=resolved.metrics.export(), media_type=CONTENT_TYPE_LATEST)

    async def get_context() -> Context:
        return Context(mediator=resolved.mediator, settings=resolved.settings)

    app.include_router(GraphQLRouter(schema, context_getter=get_context), prefix="/graphql")
    return app


__all__ = ["CORRELATION_HEADER", "EXEMPT_PATHS", "STATUS_BY_CODE", "create_app"]
