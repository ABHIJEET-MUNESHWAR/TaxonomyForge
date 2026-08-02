# syntax=docker/dockerfile:1.7
#
# TaxonomyForge API image.
#
# Two stages so the runtime image carries no compiler, no build backend and no
# test suite: the builder produces a wheel, the runtime installs only that wheel
# plus the extras this process actually uses. Editing the README therefore does
# not invalidate the dependency layer.

# ----------------------------------------------------------------- builder ---
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m pip install --no-cache-dir build==1.2.1

COPY pyproject.toml README.md LICENSE ./
COPY taxonomyforge ./taxonomyforge

RUN python -m build --wheel --outdir /wheels

# ----------------------------------------------------------------- runtime ---
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_HOST=0.0.0.0 \
    TF_PORT=8000

# curl exists for the HEALTHCHECK only. Without it the container can never
# report unhealthy and an orchestrator cannot restart a wedged process.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# A fixed non-root uid/gid keeps bind-mount ownership predictable.
RUN groupadd --gid 10001 taxonomyforge \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin taxonomyforge

WORKDIR /app

COPY --from=builder /wheels /wheels
# The API reads Postgres, caches in Redis and may call an LLM for labels.
# Kafka belongs to the worker image, so it is deliberately not installed here.
RUN python -m pip install --no-cache-dir "$(ls /wheels/*.whl)[postgres,redis,llm]" \
    && rm -rf /wheels

USER 10001:10001

EXPOSE 8000

# start-period covers the numpy import cost and the optional demo bootstrap,
# which runs a full induction; retries stop one slow request from flapping the
# container.
HEALTHCHECK --interval=15s --timeout=3s --start-period=45s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${TF_PORT}/health" || exit 1

CMD ["python", "-m", "taxonomyforge.main"]
