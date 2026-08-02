"""Uvicorn entrypoint for the API process.

Kept deliberately thin: everything interesting is in `create_app`, so this file
stays out of the coverage report and there is no logic here that only runs in
production and is therefore never tested.
"""

from __future__ import annotations

import os

from .api.app import create_app
from .config.settings import load_settings

settings = load_settings()

# Seeding a demo tenant is a deployment decision, not a code one: local runs
# want a populated taxonomy to query, and the CI smoke test needs one too, but
# a staging container pointed at a real database must never invent records.
_bootstrap = os.getenv("TF_BOOTSTRAP_DEMO", "").strip().lower()
app = create_app(bootstrap=_bootstrap in {"1", "true", "yes"} or (not _bootstrap and settings.environment == "local"))


def run() -> None:  # pragma: no cover - process entrypoint
    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "taxonomyforge.main:app",
        host=settings.host,
        port=settings.port,
        log_config=None,  # our JSON formatter is already installed
    )


if __name__ == "__main__":  # pragma: no cover
    run()
