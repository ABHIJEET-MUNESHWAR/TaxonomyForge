"""Observability: structured logs, Prometheus metrics, optional OTel traces."""

from .logging import (
    JsonFormatter,
    configure_logging,
    correlation_id,
    correlation_scope,
    get_logger,
    set_correlation_id,
)
from .metrics import Metrics, new_metrics
from .tracing import configure_tracing, span

__all__ = [
    "JsonFormatter",
    "Metrics",
    "configure_logging",
    "configure_tracing",
    "correlation_id",
    "correlation_scope",
    "get_logger",
    "new_metrics",
    "set_correlation_id",
    "span",
]
