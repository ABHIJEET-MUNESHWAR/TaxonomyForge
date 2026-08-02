"""Adapters: the outward-facing edge of the hexagon.

Every module here implements one or more ports from `app.ports`. Nothing in this
package is imported by `domain` or `app` - `container.py` is the only file that
knows which adapter is in play, which is what lets the same service run against
in-memory storage on a laptop and Postgres + Kafka + Redis in production without
a single conditional in a use case.
"""

from .memory import (
    InMemoryAssignmentReadModel,
    InMemoryCache,
    InMemoryFeedbackRepository,
    InMemoryGoldenSetStore,
    InMemoryOverrideStore,
    InMemoryReportStore,
    InMemoryTaxonomyStore,
    NullCache,
)
from .messaging import InMemoryEventPublisher, Outbox, decode_event, decode_ingest, encode_event

__all__ = [
    "InMemoryAssignmentReadModel",
    "InMemoryCache",
    "InMemoryEventPublisher",
    "InMemoryFeedbackRepository",
    "InMemoryGoldenSetStore",
    "InMemoryOverrideStore",
    "InMemoryReportStore",
    "InMemoryTaxonomyStore",
    "NullCache",
    "Outbox",
    "decode_event",
    "decode_ingest",
    "encode_event",
]
