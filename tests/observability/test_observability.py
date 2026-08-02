"""Observability: structured logs and the Prometheus surface.

Two properties matter enough to test. First, a log line must be machine-parseable
and carry the correlation id of whatever request produced it - otherwise a
distributed trace ends at the first log statement. Second, every metric must
actually be registered under the `tf_` prefix, because a dashboard that queries a
metric nobody emits is a dashboard that reads "no data" during an incident.
"""

from __future__ import annotations

import json
import logging

import pytest

from taxonomyforge.observability.logging import (
    JsonFormatter,
    configure_logging,
    correlation_id,
    correlation_scope,
    get_logger,
    set_correlation_id,
)
from taxonomyforge.observability.metrics import Metrics, new_metrics


def render(record: logging.LogRecord, service: str = "taxonomyforge") -> dict:
    return json.loads(JsonFormatter(service).format(record))


def make_record(message: str = "hello", **extra) -> logging.LogRecord:
    record = logging.LogRecord("test.logger", logging.INFO, __file__, 1, message, (), None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


class TestCorrelationId:
    def test_it_is_empty_until_something_sets_it(self) -> None:
        set_correlation_id("")
        assert correlation_id() == ""

    def test_a_scope_generates_one_when_not_given(self) -> None:
        with correlation_scope() as value:
            assert len(value) == 36
            assert correlation_id() == value

    def test_a_scope_honours_an_incoming_id(self) -> None:
        with correlation_scope("trace-7") as value:
            assert value == "trace-7"

    def test_a_scope_restores_the_previous_value(self) -> None:
        with correlation_scope("outer"):
            with correlation_scope("inner"):
                assert correlation_id() == "inner"
            assert correlation_id() == "outer"

    def test_the_scope_unwinds_even_on_failure(self) -> None:
        set_correlation_id("")
        with pytest.raises(RuntimeError), correlation_scope("doomed"):
            raise RuntimeError("boom")
        assert correlation_id() == ""

    async def test_the_id_survives_an_await(self) -> None:
        import asyncio

        with correlation_scope("async-1"):
            await asyncio.sleep(0)
            assert correlation_id() == "async-1"


class TestJsonFormatter:
    def test_a_line_is_valid_json_with_the_standard_fields(self) -> None:
        payload = render(make_record())
        assert payload["level"] == "INFO"
        assert payload["logger"] == "test.logger"
        assert payload["service"] == "taxonomyforge"
        assert payload["message"] == "hello"
        assert payload["timestamp"]

    def test_the_correlation_id_is_stamped_automatically(self) -> None:
        with correlation_scope("trace-9"):
            assert render(make_record())["correlation_id"] == "trace-9"

    def test_no_correlation_key_appears_when_there_is_none(self) -> None:
        set_correlation_id("")
        assert "correlation_id" not in render(make_record())

    def test_extra_fields_become_top_level_keys(self) -> None:
        payload = render(make_record(tenant="acme", nodes=6))
        assert payload["tenant"] == "acme"
        assert payload["nodes"] == 6

    def test_reserved_logrecord_attributes_are_not_leaked(self) -> None:
        payload = render(make_record())
        assert "pathname" not in payload
        assert "lineno" not in payload

    def test_private_extras_are_skipped(self) -> None:
        assert "_internal" not in render(make_record(_internal="noise"))

    def test_an_exception_is_rendered_as_a_string_field(self) -> None:
        try:
            raise ValueError("bad taxonomy")
        except ValueError:
            import sys

            record = make_record()
            record.exc_info = sys.exc_info()
        payload = render(record)
        assert "ValueError: bad taxonomy" in payload["exception"]

    def test_unserialisable_extras_never_break_a_log_line(self) -> None:
        payload = render(make_record(clock=object()))
        assert payload["clock"].startswith("<object")

    def test_the_service_name_is_configurable(self) -> None:
        assert render(make_record(), service="forge-eu")["service"] == "forge-eu"


class TestConfigureLogging:
    def test_json_mode_installs_the_json_formatter(self) -> None:
        configure_logging("INFO", json_output=True)
        assert isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)

    def test_plain_mode_installs_a_human_formatter(self) -> None:
        configure_logging("INFO", json_output=False)
        assert not isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)

    def test_calling_it_twice_does_not_duplicate_handlers(self) -> None:
        configure_logging("INFO")
        configure_logging("INFO")
        assert len(logging.getLogger().handlers) == 1

    def test_the_level_is_applied(self) -> None:
        configure_logging("WARNING")
        assert logging.getLogger().level == logging.WARNING
        configure_logging("INFO")

    def test_an_unknown_level_falls_back_to_info(self) -> None:
        configure_logging("LOUD")
        assert logging.getLogger().level == logging.INFO

    def test_chatty_third_party_loggers_are_quietened(self) -> None:
        configure_logging("DEBUG")
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("aiokafka").level == logging.WARNING
        configure_logging("INFO")

    def test_get_logger_returns_a_standard_logger(self) -> None:
        assert isinstance(get_logger("x.y"), logging.Logger)


class TestMetrics:
    def test_two_instances_do_not_collide_in_one_process(self) -> None:
        first, second = new_metrics(), new_metrics()
        assert first.registry is not second.registry

    def test_every_collector_uses_the_service_prefix(self, metrics: Metrics) -> None:
        exported = metrics.export().decode()
        assert "tf_requests_total" in exported
        assert " tf_" not in exported.replace("# HELP ", "").replace("# TYPE ", "")

    def test_the_headline_collectors_are_all_registered(self, metrics: Metrics) -> None:
        exported = metrics.export().decode()
        for name in (
            "tf_records_ingested_total",
            "tf_reasons_mined_total",
            "tf_cluster_silhouette",
            "tf_id_retention_ratio",
            "tf_label_churn_ratio",
            "tf_quality_gate_total",
            "tf_saga_steps_total",
            "tf_label_source_total",
            "tf_circuit_breaker_state",
            "tf_cache_total",
        ):
            assert name in exported, name

    def test_timed_records_latency_and_a_success(self, metrics: Metrics) -> None:
        with metrics.timed("induce"):
            pass
        exported = metrics.export().decode()
        assert 'operation="induce",outcome="success"' in exported
        assert 'tf_request_duration_seconds_count{operation="induce"} 1.0' in exported

    def test_timed_records_an_error_and_re_raises(self, metrics: Metrics) -> None:
        with pytest.raises(ValueError), metrics.timed("induce"):
            raise ValueError("nope")
        assert 'operation="induce",outcome="error"' in metrics.export().decode()

    @pytest.mark.parametrize(("state", "value"), [("closed", 0.0), ("half_open", 0.5), ("open", 1.0)])
    def test_breaker_state_is_numeric_so_it_can_be_alerted_on(self, metrics: Metrics, state: str, value: float) -> None:
        metrics.record_breaker("postgres", state)
        assert f'tf_circuit_breaker_state{{dependency="postgres"}} {value}' in metrics.export().decode()

    def test_an_unknown_breaker_state_is_reported_as_closed(self, metrics: Metrics) -> None:
        metrics.record_breaker("redis", "confused")
        assert 'tf_circuit_breaker_state{dependency="redis"} 0.0' in metrics.export().decode()

    def test_taxonomy_shape_is_recorded_per_tenant(self, metrics: Metrics) -> None:
        metrics.record_taxonomy("acme", nodes=7, depth=2)
        exported = metrics.export().decode()
        assert 'tf_taxonomy_nodes{tenant="acme"} 7.0' in exported
        assert 'tf_taxonomy_depth{tenant="acme"} 2.0' in exported

    def test_stability_is_recorded_per_tenant(self, metrics: Metrics) -> None:
        metrics.record_stability("acme", retention=0.9, churn=0.1, ari=0.8)
        exported = metrics.export().decode()
        assert 'tf_id_retention_ratio{tenant="acme"} 0.9' in exported
        assert 'tf_label_churn_ratio{tenant="acme"} 0.1' in exported
        assert 'tf_adjusted_rand_index{tenant="acme"} 0.8' in exported

    def test_export_is_bytes_for_the_prometheus_endpoint(self, metrics: Metrics) -> None:
        assert isinstance(metrics.export(), bytes)
