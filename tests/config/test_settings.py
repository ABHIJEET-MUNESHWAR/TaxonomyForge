"""Configuration: parsing, validation and the log-safe view.

Every one of these tests is really the same test - a bad value must be rejected
at *startup*, loudly, with the offending variable named - because the alternative
is a service that boots happily and misbehaves subtly hours later.
"""

from __future__ import annotations

import pytest

from taxonomyforge.config.settings import (
    ConfigError,
    GateSettings,
    InductionSettings,
    ResilienceSettings,
    Settings,
    load_settings,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch) -> None:
    """Start every test from a pristine environment, whatever the shell holds."""
    import os

    for name in list(os.environ):
        if name.startswith("TF_"):
            monkeypatch.delenv(name, raising=False)


class TestDefaults:
    def test_the_defaults_are_a_usable_local_service(self) -> None:
        settings = load_settings()
        assert settings.service_name == "taxonomyforge"
        assert settings.environment == "local"
        assert settings.port == 8000
        assert settings.log_json is True

    def test_no_optional_backend_is_enabled_by_default(self) -> None:
        settings = load_settings()
        assert not settings.use_postgres
        assert not settings.use_kafka
        assert not settings.use_redis
        assert not settings.use_llm

    def test_nested_sections_have_their_own_defaults(self) -> None:
        settings = Settings()
        assert settings.induction.embedding_dim == 256
        assert settings.induction.k_min < settings.induction.k_max
        assert settings.gate.min_macro_f1 == 0.45
        assert settings.resilience.retry_attempts >= 1


class TestParsing:
    def test_scalars_are_read_from_prefixed_variables(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_SERVICE_NAME", "forge-eu")
        monkeypatch.setenv("TF_PORT", "9100")
        monkeypatch.setenv("TF_LOG_LEVEL", "debug")
        settings = load_settings()
        assert settings.service_name == "forge-eu"
        assert settings.port == 9100
        assert settings.log_level == "DEBUG"

    @pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
    def test_truthy_spellings_are_all_accepted(self, monkeypatch, raw: str) -> None:
        monkeypatch.setenv("TF_LOG_JSON", raw)
        assert load_settings().log_json is True

    @pytest.mark.parametrize("raw", ["0", "false", "No", "off"])
    def test_falsy_spellings_are_all_accepted(self, monkeypatch, raw: str) -> None:
        monkeypatch.setenv("TF_LOG_JSON", raw)
        assert load_settings().log_json is False

    def test_a_blank_variable_is_treated_as_absent(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_DATABASE_URL", "   ")
        assert load_settings().use_postgres is False

    def test_a_non_numeric_int_names_the_variable(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_PORT", "eight thousand")
        with pytest.raises(ConfigError, match="TF_PORT must be an integer"):
            load_settings()

    def test_a_non_numeric_float_names_the_variable(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_LLM_TIMEOUT_SECONDS", "quickly")
        with pytest.raises(ConfigError, match="TF_LLM_TIMEOUT_SECONDS must be a number"):
            load_settings()

    def test_an_unparseable_boolean_names_the_variable(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_LOG_JSON", "maybe")
        with pytest.raises(ConfigError, match="TF_LOG_JSON must be a boolean"):
            load_settings()

    def test_nested_sections_read_their_own_variables(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_EMBEDDING_DIM", "64")
        monkeypatch.setenv("TF_GATE_MIN_MACRO_F1", "0.8")
        monkeypatch.setenv("TF_RETRY_ATTEMPTS", "5")
        settings = load_settings()
        assert settings.induction.embedding_dim == 64
        assert settings.gate.min_macro_f1 == 0.8
        assert settings.resilience.retry_attempts == 5


class TestTopLevelValidation:
    @pytest.mark.parametrize(
        ("name", "value", "message"),
        [
            ("TF_PORT", "0", "TF_PORT must be in"),
            ("TF_PORT", "70000", "TF_PORT must be in"),
            ("TF_LOG_LEVEL", "CHATTY", "not a level name"),
            ("TF_DB_SHARDS", "0", "TF_DB_SHARDS must be >= 1"),
            ("TF_DB_POOL_MIN", "0", "pool sizes must satisfy"),
            ("TF_CACHE_TTL_SECONDS", "-1", "TF_CACHE_TTL_SECONDS must be >= 0"),
            ("TF_LLM_TIMEOUT_SECONDS", "0", "TF_LLM_TIMEOUT_SECONDS must be > 0"),
            ("TF_LLM_MAX_CALLS_PER_INDUCTION", "-1", "must be >= 0"),
            ("TF_JUDGE_SAMPLE_SIZE", "-1", "TF_JUDGE_SAMPLE_SIZE must be >= 0"),
            ("TF_API_RATE_LIMIT_PER_SECOND", "0", "must be > 0"),
            ("TF_API_RATE_LIMIT_BURST", "0", "must be >= 1"),
            ("TF_GRAPHQL_MAX_PAGE_SIZE", "0", "must be >= 1"),
        ],
    )
    def test_out_of_range_values_are_refused(self, monkeypatch, name: str, value: str, message: str) -> None:
        monkeypatch.setenv(name, value)
        with pytest.raises(ConfigError, match=message):
            load_settings()

    def test_an_inverted_pool_range_is_refused(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_DB_POOL_MIN", "20")
        monkeypatch.setenv("TF_DB_POOL_MAX", "5")
        with pytest.raises(ConfigError, match="pool sizes"):
            load_settings()

    def test_half_configured_llm_credentials_are_refused(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_LLM_BASE_URL", "https://api.example.com")
        with pytest.raises(ConfigError, match="TF_LLM_API_KEY is missing"):
            load_settings()

    def test_an_api_key_without_an_endpoint_is_refused(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_LLM_API_KEY", "sk-test")
        with pytest.raises(ConfigError, match="TF_LLM_BASE_URL is missing"):
            load_settings()

    def test_a_complete_llm_configuration_enables_the_agent(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_LLM_BASE_URL", "https://api.example.com")
        monkeypatch.setenv("TF_LLM_API_KEY", "sk-test")
        assert load_settings().use_llm is True


class TestSectionValidation:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"timeout_seconds": 0.0}, "TIMEOUT_SECONDS must be > 0"),
            ({"retry_attempts": 0}, "RETRY_ATTEMPTS must be >= 1"),
            ({"retry_base_delay": 2.0, "retry_max_delay": 1.0}, "retry delays"),
            ({"retry_base_delay": -1.0}, "retry delays"),
            ({"breaker_failure_threshold": 0}, "BREAKER_FAILURE_THRESHOLD"),
            ({"breaker_reset_seconds": 0.0}, "BREAKER_RESET_SECONDS"),
            ({"bulkhead_limit": 0}, "BULKHEAD_LIMIT"),
            ({"rate_limit_per_second": 0.0}, "RATE_LIMIT_PER_SECOND"),
            ({"rate_limit_burst": 0}, "RATE_LIMIT_BURST"),
        ],
    )
    def test_resilience_rejects_impossible_policies(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            ResilienceSettings(**kwargs)

    def test_resilience_converts_to_a_policy_config(self) -> None:
        settings = ResilienceSettings(timeout_seconds=3.0, retry_attempts=4, bulkhead_limit=7)
        config = settings.to_policy_config()
        assert config.timeout_seconds == 3.0
        assert config.retry.max_attempts == 4
        assert config.bulkhead_max_concurrent == 7

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"embedding_dim": 4}, "EMBEDDING_DIM must be >= 8"),
            ({"min_records": 0}, "MIN_RECORDS must be >= 1"),
            ({"k_min": 0}, "k_min <= k_max"),
            ({"k_min": 9, "k_max": 3}, "k_min <= k_max"),
            ({"max_iterations": 0}, "MAX_ITERATIONS"),
            ({"tolerance": 0.0}, "TOLERANCE must be in"),
            ({"tolerance": 1.0}, "TOLERANCE must be in"),
            ({"merge_threshold": 1.5}, "MERGE_THRESHOLD"),
            ({"max_children": 1}, "MAX_CHILDREN"),
            ({"match_threshold": 2.0}, "MATCH_THRESHOLD"),
            ({"match_threshold": 0.3, "split_threshold": 0.9}, "SPLIT_THRESHOLD"),
            ({"reason_top_k": 0}, "REASON_TOP_K"),
            ({"calibration_method": "vibes"}, "CALIBRATION_METHOD"),
        ],
    )
    def test_induction_rejects_impossible_parameters(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            InductionSettings(**kwargs)

    @pytest.mark.parametrize(
        "field_name",
        [
            "min_macro_f1",
            "min_micro_f1",
            "min_coverage",
            "max_abstain_rate",
            "min_id_retention",
            "max_label_churn",
            "max_calibration_error",
            "min_judge_score",
        ],
    )
    def test_every_gate_threshold_must_be_a_probability(self, field_name: str) -> None:
        with pytest.raises(ConfigError, match="must be in"):
            GateSettings(**{field_name: 1.5})

    def test_a_gate_at_the_boundaries_is_accepted(self) -> None:
        gate = GateSettings(min_macro_f1=0.0, max_label_churn=1.0)
        assert gate.min_macro_f1 == 0.0
        assert gate.max_label_churn == 1.0


class TestDescribe:
    def test_the_log_view_never_contains_the_api_key(self) -> None:
        settings = Settings(llm_base_url="https://api.example.com", llm_api_key="sk-secret")
        described = settings.describe()
        assert "sk-secret" not in repr(described)
        assert "llm_api_key" not in described

    def test_the_model_name_is_hidden_when_the_llm_is_off(self) -> None:
        assert Settings().describe()["llm_model"] is None

    def test_the_model_name_is_shown_when_the_llm_is_on(self) -> None:
        settings = Settings(llm_base_url="https://api.example.com", llm_api_key="sk-test")
        assert settings.describe()["llm_model"] == "gpt-4o-mini"

    def test_the_view_reports_which_backends_are_wired(self) -> None:
        settings = Settings(
            database_url="postgres://x", kafka_brokers="k:9092", redis_url="redis://r", otlp_endpoint="http://o"
        )
        described = settings.describe()
        assert described["postgres"] is True
        assert described["kafka"] is True
        assert described["redis"] is True
        assert described["tracing"] is True

    def test_the_view_is_json_serialisable(self) -> None:
        import json

        assert json.loads(json.dumps(Settings().describe()))["service_name"] == "taxonomyforge"


class TestImmutability:
    def test_settings_cannot_be_mutated_after_validation(self) -> None:
        settings = Settings()
        with pytest.raises((AttributeError, TypeError)):
            settings.port = 9999  # type: ignore[misc]

    def test_sections_cannot_be_mutated_either(self) -> None:
        with pytest.raises((AttributeError, TypeError)):
            Settings().gate.min_macro_f1 = 0.99  # type: ignore[misc]
