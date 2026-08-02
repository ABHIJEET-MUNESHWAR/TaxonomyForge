"""Typed configuration, read once from the environment.

Two rules make configuration boring, which is what you want from it:

1. **Parse at the edge, into frozen dataclasses.** Every value is coerced and
   range-checked exactly once, at startup, in `load_settings()`. Nothing
   downstream ever calls `os.environ` or `int(...)` on a config value, so a typo
   in a compose file fails the process immediately with a precise message
   instead of raising a `ValueError` inside a request handler at 3am.
2. **Absence is a decision, not a failure.** Every infrastructure dependency is
   optional. No `TF_DATABASE_URL` means the in-memory adapter; no
   `TF_LLM_API_KEY` means the deterministic labeller. The service always boots.

Empty string is treated as unset, because `TF_DATABASE_URL=` in a `.env` file is
how people disable things, and honouring it literally produces a confusing
connection error instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from ..resilience import PolicyConfig, RetryPolicy

_PREFIX = "TF_"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


class ConfigError(ValueError):
    """Raised when the environment describes an impossible service."""


def _key(name: str) -> str:
    return f"{_PREFIX}{name}"


def _get(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(_key(name))
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _get_int(name: str, default: int) -> int:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{_key(name)} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = _get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{_key(name)} must be a number, got {raw!r}") from exc


def _get_bool(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ConfigError(f"{_key(name)} must be a boolean, got {raw!r}")


@dataclass(frozen=True, slots=True)
class ResilienceSettings:
    """Knobs for the timeout/retry/breaker/bulkhead/rate-limit stack."""

    timeout_seconds: float = 5.0
    retry_attempts: int = 3
    retry_base_delay: float = 0.05
    retry_max_delay: float = 2.0
    breaker_failure_threshold: int = 5
    breaker_reset_seconds: float = 15.0
    bulkhead_limit: int = 16
    rate_limit_per_second: float = 50.0
    rate_limit_burst: int = 100

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ConfigError("TF_TIMEOUT_SECONDS must be > 0")
        if self.retry_attempts < 1:
            raise ConfigError("TF_RETRY_ATTEMPTS must be >= 1")
        if self.retry_base_delay < 0 or self.retry_max_delay < self.retry_base_delay:
            raise ConfigError("retry delays must satisfy 0 <= base <= max")
        if self.breaker_failure_threshold < 1:
            raise ConfigError("TF_BREAKER_FAILURE_THRESHOLD must be >= 1")
        if self.breaker_reset_seconds <= 0:
            raise ConfigError("TF_BREAKER_RESET_SECONDS must be > 0")
        if self.bulkhead_limit < 1:
            raise ConfigError("TF_BULKHEAD_LIMIT must be >= 1")
        if self.rate_limit_per_second <= 0:
            raise ConfigError("TF_RATE_LIMIT_PER_SECOND must be > 0")
        if self.rate_limit_burst < 1:
            raise ConfigError("TF_RATE_LIMIT_BURST must be >= 1")

    def to_policy_config(self) -> PolicyConfig:
        return PolicyConfig(
            timeout_seconds=self.timeout_seconds,
            retry=RetryPolicy(
                max_attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
                max_delay=self.retry_max_delay,
            ),
            failure_threshold=self.breaker_failure_threshold,
            open_duration_seconds=self.breaker_reset_seconds,
            rate_limit_capacity=self.rate_limit_burst,
            rate_limit_refill_per_second=self.rate_limit_per_second,
            bulkhead_max_concurrent=self.bulkhead_limit,
        )

    @classmethod
    def from_env(cls) -> ResilienceSettings:
        return cls(
            timeout_seconds=_get_float("TIMEOUT_SECONDS", 5.0),
            retry_attempts=_get_int("RETRY_ATTEMPTS", 3),
            retry_base_delay=_get_float("RETRY_BASE_DELAY", 0.05),
            retry_max_delay=_get_float("RETRY_MAX_DELAY", 2.0),
            breaker_failure_threshold=_get_int("BREAKER_FAILURE_THRESHOLD", 5),
            breaker_reset_seconds=_get_float("BREAKER_RESET_SECONDS", 15.0),
            bulkhead_limit=_get_int("BULKHEAD_LIMIT", 16),
            rate_limit_per_second=_get_float("RATE_LIMIT_PER_SECOND", 50.0),
            rate_limit_burst=_get_int("RATE_LIMIT_BURST", 100),
        )


@dataclass(frozen=True, slots=True)
class InductionSettings:
    """The numeric behaviour of the pipeline, per deployment."""

    embedding_dim: int = 256
    embedding_seed: int = 1337
    min_records: int = 12
    k_min: int = 2
    k_max: int = 12
    max_iterations: int = 100
    tolerance: float = 1e-6
    merge_threshold: float = 0.62
    max_children: int = 8
    match_threshold: float = 0.55
    split_threshold: float = 0.45
    score_threshold: float = 0.35
    margin_threshold: float = 0.05
    reason_top_k: int = 5
    calibration_method: str = "platt"

    def __post_init__(self) -> None:
        if self.embedding_dim < 8:
            raise ConfigError("TF_EMBEDDING_DIM must be >= 8")
        if self.min_records < 1:
            raise ConfigError("TF_MIN_RECORDS must be >= 1")
        if self.k_min < 1 or self.k_max < self.k_min:
            raise ConfigError("TF_K_MIN/TF_K_MAX must satisfy 1 <= k_min <= k_max")
        if self.max_iterations < 1:
            raise ConfigError("TF_MAX_ITERATIONS must be >= 1")
        if not 0.0 < self.tolerance < 1.0:
            raise ConfigError("TF_TOLERANCE must be in (0, 1)")
        if not 0.0 <= self.merge_threshold <= 1.0:
            raise ConfigError("TF_MERGE_THRESHOLD must be in [0, 1]")
        if self.max_children < 2:
            raise ConfigError("TF_MAX_CHILDREN must be >= 2")
        if not 0.0 <= self.match_threshold <= 1.0:
            raise ConfigError("TF_MATCH_THRESHOLD must be in [0, 1]")
        if self.split_threshold > self.match_threshold:
            raise ConfigError("TF_SPLIT_THRESHOLD must not exceed TF_MATCH_THRESHOLD")
        if self.reason_top_k < 1:
            raise ConfigError("TF_REASON_TOP_K must be >= 1")
        if self.calibration_method not in {"platt", "isotonic", "identity"}:
            raise ConfigError("TF_CALIBRATION_METHOD must be platt, isotonic or identity")

    @classmethod
    def from_env(cls) -> InductionSettings:
        return cls(
            embedding_dim=_get_int("EMBEDDING_DIM", 256),
            embedding_seed=_get_int("EMBEDDING_SEED", 1337),
            min_records=_get_int("MIN_RECORDS", 12),
            k_min=_get_int("K_MIN", 2),
            k_max=_get_int("K_MAX", 12),
            max_iterations=_get_int("MAX_ITERATIONS", 100),
            tolerance=_get_float("TOLERANCE", 1e-6),
            merge_threshold=_get_float("MERGE_THRESHOLD", 0.62),
            max_children=_get_int("MAX_CHILDREN", 8),
            match_threshold=_get_float("MATCH_THRESHOLD", 0.55),
            split_threshold=_get_float("SPLIT_THRESHOLD", 0.45),
            score_threshold=_get_float("SCORE_THRESHOLD", 0.35),
            margin_threshold=_get_float("MARGIN_THRESHOLD", 0.05),
            reason_top_k=_get_int("REASON_TOP_K", 5),
            calibration_method=(_get("CALIBRATION_METHOD", "platt") or "platt").lower(),
        )


@dataclass(frozen=True, slots=True)
class GateSettings:
    """Promotion thresholds. Deliberately separate so ops can tune them alone."""

    min_macro_f1: float = 0.45
    min_micro_f1: float = 0.45
    min_coverage: float = 0.60
    max_abstain_rate: float = 0.40
    min_id_retention: float = 0.70
    max_label_churn: float = 0.50
    max_calibration_error: float = 0.20
    min_judge_score: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "min_macro_f1",
            "min_micro_f1",
            "min_coverage",
            "max_abstain_rate",
            "min_id_retention",
            "max_label_churn",
            "max_calibration_error",
            "min_judge_score",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"{_key(name.upper())} must be in [0, 1]")

    @classmethod
    def from_env(cls) -> GateSettings:
        return cls(
            min_macro_f1=_get_float("GATE_MIN_MACRO_F1", 0.45),
            min_micro_f1=_get_float("GATE_MIN_MICRO_F1", 0.45),
            min_coverage=_get_float("GATE_MIN_COVERAGE", 0.60),
            max_abstain_rate=_get_float("GATE_MAX_ABSTAIN_RATE", 0.40),
            min_id_retention=_get_float("GATE_MIN_ID_RETENTION", 0.70),
            max_label_churn=_get_float("GATE_MAX_LABEL_CHURN", 0.50),
            max_calibration_error=_get_float("GATE_MAX_CALIBRATION_ERROR", 0.20),
            min_judge_score=_get_float("GATE_MIN_JUDGE_SCORE", 0.0),
        )


@dataclass(frozen=True, slots=True)
class Settings:
    """The complete, validated configuration of one process."""

    service_name: str = "taxonomyforge"
    environment: str = "local"
    host: str = "0.0.0.0"  # noqa: S104 - containers must bind all interfaces
    port: int = 8000
    log_level: str = "INFO"
    log_json: bool = True
    otlp_endpoint: str | None = None

    database_url: str | None = None
    db_shards: int = 4
    db_pool_min: int = 1
    db_pool_max: int = 10

    kafka_brokers: str | None = None
    kafka_topic: str = "taxonomyforge.events"
    kafka_ingest_topic: str = "taxonomyforge.ingest"
    kafka_group_id: str = "taxonomyforge-worker"

    redis_url: str | None = None
    cache_ttl_seconds: int = 300

    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 20.0
    llm_max_calls_per_induction: int = 64
    judge_sample_size: int = 12

    api_rate_limit_per_second: float = 100.0
    api_rate_limit_burst: int = 200
    graphql_max_page_size: int = 200

    resilience: ResilienceSettings = field(default_factory=ResilienceSettings)
    induction: InductionSettings = field(default_factory=InductionSettings)
    gate: GateSettings = field(default_factory=GateSettings)

    @property
    def use_postgres(self) -> bool:
        return bool(self.database_url)

    @property
    def use_kafka(self) -> bool:
        return bool(self.kafka_brokers)

    @property
    def use_redis(self) -> bool:
        return bool(self.redis_url)

    @property
    def use_llm(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key)

    def describe(self) -> dict[str, object]:
        """A log-safe view. The API key is never included, not even redacted."""
        return {
            "service_name": self.service_name,
            "environment": self.environment,
            "host": self.host,
            "port": self.port,
            "log_level": self.log_level,
            "log_json": self.log_json,
            "tracing": bool(self.otlp_endpoint),
            "postgres": self.use_postgres,
            "db_shards": self.db_shards,
            "kafka": self.use_kafka,
            "redis": self.use_redis,
            "llm": self.use_llm,
            "llm_model": self.llm_model if self.use_llm else None,
            "embedding_dim": self.induction.embedding_dim,
            "k_range": [self.induction.k_min, self.induction.k_max],
        }


def load_settings() -> Settings:
    """Read the environment once. The only place `os.environ` is consulted."""
    settings = Settings(
        service_name=_get("SERVICE_NAME", "taxonomyforge") or "taxonomyforge",
        environment=_get("ENVIRONMENT", "local") or "local",
        host=_get("HOST", "0.0.0.0") or "0.0.0.0",  # noqa: S104
        port=_get_int("PORT", 8000),
        log_level=(_get("LOG_LEVEL", "INFO") or "INFO").upper(),
        log_json=_get_bool("LOG_JSON", True),
        otlp_endpoint=_get("OTLP_ENDPOINT"),
        database_url=_get("DATABASE_URL"),
        db_shards=_get_int("DB_SHARDS", 4),
        db_pool_min=_get_int("DB_POOL_MIN", 1),
        db_pool_max=_get_int("DB_POOL_MAX", 10),
        kafka_brokers=_get("KAFKA_BROKERS"),
        kafka_topic=_get("KAFKA_TOPIC", "taxonomyforge.events") or "taxonomyforge.events",
        kafka_ingest_topic=_get("KAFKA_INGEST_TOPIC", "taxonomyforge.ingest") or "taxonomyforge.ingest",
        kafka_group_id=_get("KAFKA_GROUP_ID", "taxonomyforge-worker") or "taxonomyforge-worker",
        redis_url=_get("REDIS_URL"),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", 300),
        llm_base_url=_get("LLM_BASE_URL"),
        llm_api_key=_get("LLM_API_KEY"),
        llm_model=_get("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        llm_timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", 20.0),
        llm_max_calls_per_induction=_get_int("LLM_MAX_CALLS_PER_INDUCTION", 64),
        judge_sample_size=_get_int("JUDGE_SAMPLE_SIZE", 12),
        api_rate_limit_per_second=_get_float("API_RATE_LIMIT_PER_SECOND", 100.0),
        api_rate_limit_burst=_get_int("API_RATE_LIMIT_BURST", 200),
        graphql_max_page_size=_get_int("GRAPHQL_MAX_PAGE_SIZE", 200),
        resilience=ResilienceSettings.from_env(),
        induction=InductionSettings.from_env(),
        gate=GateSettings.from_env(),
    )
    _validate(settings)
    return settings


def _validate(settings: Settings) -> None:
    """Cross-field checks that no single field can make on its own."""
    if not 1 <= settings.port <= 65535:
        raise ConfigError("TF_PORT must be in [1, 65535]")
    if settings.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}:
        raise ConfigError(f"TF_LOG_LEVEL is not a level name: {settings.log_level}")
    if settings.db_shards < 1:
        raise ConfigError("TF_DB_SHARDS must be >= 1")
    if settings.db_pool_min < 1 or settings.db_pool_max < settings.db_pool_min:
        raise ConfigError("pool sizes must satisfy 1 <= min <= max")
    if settings.cache_ttl_seconds < 0:
        raise ConfigError("TF_CACHE_TTL_SECONDS must be >= 0")
    if settings.llm_timeout_seconds <= 0:
        raise ConfigError("TF_LLM_TIMEOUT_SECONDS must be > 0")
    if settings.llm_max_calls_per_induction < 0:
        raise ConfigError("TF_LLM_MAX_CALLS_PER_INDUCTION must be >= 0")
    if settings.judge_sample_size < 0:
        raise ConfigError("TF_JUDGE_SAMPLE_SIZE must be >= 0")
    if settings.api_rate_limit_per_second <= 0:
        raise ConfigError("TF_API_RATE_LIMIT_PER_SECOND must be > 0")
    if settings.api_rate_limit_burst < 1:
        raise ConfigError("TF_API_RATE_LIMIT_BURST must be >= 1")
    if settings.graphql_max_page_size < 1:
        raise ConfigError("TF_GRAPHQL_MAX_PAGE_SIZE must be >= 1")
    if settings.llm_base_url and not settings.llm_api_key:
        raise ConfigError("TF_LLM_BASE_URL is set but TF_LLM_API_KEY is missing")
    if settings.llm_api_key and not settings.llm_base_url:
        raise ConfigError("TF_LLM_API_KEY is set but TF_LLM_BASE_URL is missing")
