"""OpenTelemetry tracing, degrading to a no-op when the SDK is absent.

The service must run in a bare `pip install -e .` environment (and in CI)
without OTel installed, so tracing is strictly optional and every call site uses
the same `span()` context manager either way.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_tracer: Any | None = None


@contextmanager
def _noop(name: str, **attributes: object) -> Iterator[None]:
    del name, attributes
    yield


def configure_tracing(service_name: str, otlp_endpoint: str) -> bool:
    """Returns True when real tracing was enabled."""
    global _tracer
    if not otlp_endpoint:
        return False
    try:  # pragma: no cover - exercised only when the OTel extra is installed
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer(service_name)
        return True
    except Exception:  # pragma: no cover - missing extra or bad endpoint
        _tracer = None
        return False


@contextmanager
def span(name: str, **attributes: object) -> Iterator[None]:
    if _tracer is None:
        with _noop(name, **attributes):
            yield
        return
    with _tracer.start_as_current_span(name) as current:  # pragma: no cover
        for key, value in attributes.items():
            current.set_attribute(key, value)
        yield
