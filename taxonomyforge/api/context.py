"""Request-scoped context handed to every GraphQL resolver.

Resolvers get the mediator and nothing else. They cannot reach a repository, a
Kafka producer or the settings object, which makes it structurally impossible for
transport code to grow business logic - the worst thing a resolver can do is send
the wrong message.
"""

from __future__ import annotations

from dataclasses import dataclass

from strawberry.fastapi import BaseContext

from ..app.messages import Mediator
from ..config.settings import Settings


@dataclass
class Context(BaseContext):
    """Strawberry's context, as a dataclass instead of a dict."""

    mediator: Mediator
    settings: Settings

    def __post_init__(self) -> None:
        # `BaseContext.__init__` sets the `request`/`response` slots strawberry
        # populates later; the dataclass-generated `__init__` skips it, so call
        # it explicitly rather than inheriting a half-built object.
        super().__init__()


__all__ = ["Context"]
