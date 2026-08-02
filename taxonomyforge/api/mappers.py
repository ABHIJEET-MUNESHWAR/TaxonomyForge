"""Translation between application dictionaries and GraphQL scalars.

The application layer returns plain dictionaries, which is deliberate - it keeps
`app` free of any GraphQL import. The cost is that this module has to be careful
about the two places a dict and a GraphQL type disagree:

* **Optional numbers.** GraphQL has no "absent number", so an optional float
  arrives as `SENTINEL` and is mapped back to `None`. Using `0.0` for "missing"
  would silently claim a quality score of zero.
* **Free-form JSON.** Reports are nested and their shape depends on the report
  kind, so they are exposed as a JSON scalar rather than fifty leaf types nobody
  will query.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

SENTINEL = -1.0


def optional_float(value: float | None) -> float:
    """Application float -> GraphQL float, using the sentinel for absence."""
    return SENTINEL if value is None else float(value)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce anything number-shaped, defaulting rather than raising.

    Resolvers must not 500 because one report field was written as a string by
    an older version of the service.
    """
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result == result else default  # NaN never equals itself


def json_scalar(value: Any) -> str:
    """Render a nested payload as a JSON string for the JSON scalar field."""
    return json.dumps(clean_mapping(value) if isinstance(value, Mapping) else value, default=str)


def clean_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively make a mapping JSON-safe without losing information."""
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            result[str(key)] = clean_mapping(item)
        elif isinstance(item, (list, tuple)):
            result[str(key)] = [clean_mapping(entry) if isinstance(entry, Mapping) else entry for entry in item]
        else:
            result[str(key)] = item
    return result


__all__ = ["SENTINEL", "clean_mapping", "json_scalar", "optional_float", "safe_float"]
