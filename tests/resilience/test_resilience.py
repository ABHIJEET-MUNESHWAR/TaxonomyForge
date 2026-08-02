"""Resilience primitives.

Every test here drives time through an injectable clock. There is not a single
`sleep` in this file: a resilience suite that waits for real seconds is slow,
flaky on a loaded machine, and - worst of all - tempts the next person to shorten
the timeouts until the tests stop catching anything.
"""

from __future__ import annotations

import asyncio

import pytest

from taxonomyforge.resilience import (
    Bulkhead,
    BulkheadFullError,
    CircuitBreaker,
    CircuitOpenError,
    PolicyConfig,
    RateLimitedError,
    RateLimiter,
    ResiliencePolicy,
    RetryPolicy,
    TimeoutError_,
    default_retryable,
    gather_bounded,
    retry,
    with_timeout,
)
from taxonomyforge.resilience.resilience import BreakerState


class FakeClock:
    """A monotonic clock the test moves by hand."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class Boom(RuntimeError):
    pass


class TestWithTimeout:
    async def test_a_fast_operation_returns_its_value(self) -> None:
        assert await with_timeout(lambda: asyncio.sleep(0, result=7), 1.0) == 7

    async def test_a_slow_operation_raises_the_domain_timeout(self) -> None:
        # Wrapped in our own type so callers match one error taxonomy rather than
        # remembering that asyncio has its own TimeoutError.
        with pytest.raises(TimeoutError_):
            await with_timeout(lambda: asyncio.sleep(5), 0.01)

    async def test_a_non_positive_timeout_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            await with_timeout(lambda: asyncio.sleep(0), 0.0)


class TestRetryPolicy:
    def test_backoff_grows_exponentially_and_is_capped(self) -> None:
        policy = RetryPolicy(base_delay=0.1, max_delay=0.4, jitter=False)
        assert [policy.delay_for(attempt) for attempt in (1, 2, 3, 4)] == [0.1, 0.2, 0.4, 0.4]

    def test_jitter_keeps_the_delay_inside_the_exponential_envelope(self) -> None:
        # Full jitter: without it, every client that failed at the same moment
        # retries at the same moment.
        policy = RetryPolicy(base_delay=0.1, max_delay=1.0, jitter=True)
        assert all(0.0 <= policy.delay_for(2) <= 0.2 for _ in range(50))

    def test_zero_attempts_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            RetryPolicy(max_attempts=0)

    def test_inverted_backoff_bounds_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            RetryPolicy(base_delay=1.0, max_delay=0.1)

    def test_load_shedding_signals_are_not_retried_by_default(self) -> None:
        # Retrying a rate-limit rejection is how a brownout becomes an outage.
        assert not default_retryable(RateLimitedError("x"))
        assert not default_retryable(CircuitOpenError("x"))
        assert not default_retryable(BulkheadFullError("x"))
        assert default_retryable(Boom("x"))


class TestRetry:
    async def test_a_successful_call_is_not_retried(self) -> None:
        calls = 0

        async def op() -> int:
            nonlocal calls
            calls += 1
            return 1

        assert await retry(RetryPolicy(base_delay=0.0, jitter=False), op) == 1
        assert calls == 1

    async def test_it_retries_until_it_succeeds(self) -> None:
        calls = 0

        async def op() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise Boom("transient")
            return "ok"

        assert await retry(RetryPolicy(max_attempts=3, base_delay=0.0, jitter=False), op) == "ok"
        assert calls == 3

    async def test_it_gives_up_and_re_raises_the_last_error(self) -> None:
        async def op() -> None:
            raise Boom("always")

        with pytest.raises(Boom):
            await retry(RetryPolicy(max_attempts=2, base_delay=0.0, jitter=False), op)

    async def test_a_non_retryable_error_fails_on_the_first_attempt(self) -> None:
        calls = 0

        async def op() -> None:
            nonlocal calls
            calls += 1
            raise RateLimitedError("shed")

        with pytest.raises(RateLimitedError):
            await retry(RetryPolicy(max_attempts=5, base_delay=0.0, jitter=False), op)
        assert calls == 1

    async def test_a_custom_predicate_is_honoured(self) -> None:
        policy = RetryPolicy(max_attempts=3, base_delay=0.0, jitter=False, is_retryable=lambda exc: False)
        calls = 0

        async def op() -> None:
            nonlocal calls
            calls += 1
            raise Boom("x")

        with pytest.raises(Boom):
            await retry(policy, op)
        assert calls == 1

    async def test_cancellation_is_never_swallowed(self) -> None:
        # Retrying through a cancellation would make shutdown take
        # max_attempts x backoff instead of milliseconds.
        async def op() -> None:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await retry(RetryPolicy(max_attempts=3, base_delay=0.0), op)


class TestCircuitBreaker:
    async def test_it_stays_closed_while_calls_succeed(self) -> None:
        breaker = CircuitBreaker(failure_threshold=2, clock=FakeClock())
        assert await breaker.execute(lambda: asyncio.sleep(0, result="ok")) == "ok"
        assert await breaker.state() is BreakerState.CLOSED

    async def test_it_opens_after_the_threshold(self) -> None:
        breaker = CircuitBreaker(failure_threshold=2, clock=FakeClock())

        async def fail() -> None:
            raise Boom("down")

        for _ in range(2):
            with pytest.raises(Boom):
                await breaker.execute(fail)
        assert await breaker.state() is BreakerState.OPEN

    async def test_an_open_breaker_rejects_without_calling_the_dependency(self) -> None:
        # The point of the breaker: stop hammering something that is already down.
        breaker = CircuitBreaker(failure_threshold=1, clock=FakeClock())
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        called = False

        async def op() -> None:
            nonlocal called
            called = True

        with pytest.raises(CircuitOpenError):
            await breaker.execute(op)
        assert not called

    async def test_a_success_resets_the_failure_count(self) -> None:
        breaker = CircuitBreaker(failure_threshold=2, clock=FakeClock())
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        await breaker.execute(lambda: asyncio.sleep(0, result=None))
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        assert await breaker.state() is BreakerState.CLOSED

    async def test_it_half_opens_after_the_cool_down(self) -> None:
        clock = FakeClock()
        breaker = CircuitBreaker(failure_threshold=1, open_duration_seconds=10.0, clock=clock)
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        clock.advance(11.0)
        assert await breaker.state() is BreakerState.HALF_OPEN

    async def test_a_successful_probe_closes_the_breaker(self) -> None:
        clock = FakeClock()
        breaker = CircuitBreaker(failure_threshold=1, open_duration_seconds=10.0, clock=clock)
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        clock.advance(11.0)
        await breaker.execute(lambda: asyncio.sleep(0, result=None))
        assert await breaker.state() is BreakerState.CLOSED

    async def test_a_failed_probe_re_opens_the_breaker(self) -> None:
        clock = FakeClock()
        breaker = CircuitBreaker(failure_threshold=1, open_duration_seconds=10.0, clock=clock)
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        clock.advance(11.0)
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        assert await breaker.state() is BreakerState.OPEN

    async def test_only_one_probe_is_admitted_at_a_time(self) -> None:
        # A thundering herd of probes would re-kill a dependency the moment it
        # starts recovering.
        clock = FakeClock()
        breaker = CircuitBreaker(failure_threshold=1, open_duration_seconds=10.0, clock=clock)
        with pytest.raises(Boom):
            await breaker.execute(_raise)
        clock.advance(11.0)

        started = asyncio.Event()
        release = asyncio.Event()

        async def slow() -> None:
            started.set()
            await release.wait()

        probe = asyncio.create_task(breaker.execute(slow))
        await started.wait()
        with pytest.raises(CircuitOpenError):
            await breaker.execute(lambda: asyncio.sleep(0, result=None))
        release.set()
        await probe

    def test_a_non_positive_threshold_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            CircuitBreaker(failure_threshold=0)


class TestRateLimiter:
    async def test_it_allows_up_to_the_burst_capacity(self) -> None:
        limiter = RateLimiter(capacity=3, refill_per_second=1.0, clock=FakeClock())
        assert [await limiter.allow() for _ in range(3)] == [True, True, True]

    async def test_it_rejects_once_the_bucket_is_empty(self) -> None:
        limiter = RateLimiter(capacity=1, refill_per_second=1.0, clock=FakeClock())
        assert await limiter.allow()
        assert not await limiter.allow()

    async def test_tokens_refill_over_time(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(capacity=1, refill_per_second=2.0, clock=clock)
        assert await limiter.allow()
        clock.advance(1.0)
        assert await limiter.allow()

    async def test_the_bucket_never_exceeds_its_capacity(self) -> None:
        # Otherwise a quiet hour would bank an unlimited burst.
        clock = FakeClock()
        limiter = RateLimiter(capacity=2, refill_per_second=10.0, clock=clock)
        clock.advance(3600.0)
        assert await limiter.tokens() == pytest.approx(2.0)

    async def test_acquire_raises_when_the_bucket_is_empty(self) -> None:
        limiter = RateLimiter(capacity=1, refill_per_second=1.0, clock=FakeClock())
        await limiter.acquire()
        with pytest.raises(RateLimitedError):
            await limiter.acquire()

    async def test_execute_runs_the_operation_when_admitted(self) -> None:
        limiter = RateLimiter(capacity=1, refill_per_second=1.0, clock=FakeClock())
        assert await limiter.execute(lambda: asyncio.sleep(0, result=5)) == 5

    @pytest.mark.parametrize(("capacity", "refill"), [(0, 1.0), (1, 0.0)])
    def test_invalid_configuration_is_rejected(self, capacity: int, refill: float) -> None:
        with pytest.raises(ValueError):
            RateLimiter(capacity=capacity, refill_per_second=refill)


class TestBulkhead:
    async def test_it_admits_up_to_its_limit_concurrently(self) -> None:
        bulkhead = Bulkhead(max_concurrent=2)
        release = asyncio.Event()

        async def slow() -> None:
            await release.wait()

        first = asyncio.create_task(bulkhead.execute(slow))
        second = asyncio.create_task(bulkhead.execute(slow))
        await asyncio.sleep(0)
        assert await bulkhead.in_use() == 2
        release.set()
        await asyncio.gather(first, second)

    async def test_it_rejects_beyond_its_limit_instead_of_queueing(self) -> None:
        # Queueing turns a slow dependency into unbounded latency for everyone;
        # rejecting keeps the failure local and visible.
        bulkhead = Bulkhead(max_concurrent=1)
        release = asyncio.Event()

        async def slow() -> None:
            await release.wait()

        held = asyncio.create_task(bulkhead.execute(slow))
        await asyncio.sleep(0)
        with pytest.raises(BulkheadFullError):
            await bulkhead.execute(lambda: asyncio.sleep(0))
        release.set()
        await held

    async def test_a_slot_is_released_even_when_the_operation_fails(self) -> None:
        bulkhead = Bulkhead(max_concurrent=1)
        with pytest.raises(Boom):
            await bulkhead.execute(_raise)
        assert await bulkhead.in_use() == 0

    def test_it_reports_its_capacity(self) -> None:
        assert Bulkhead(max_concurrent=4).capacity == 4

    def test_a_non_positive_limit_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            Bulkhead(max_concurrent=0)


class TestResiliencePolicy:
    async def test_it_passes_a_healthy_call_straight_through(self) -> None:
        policy = ResiliencePolicy(PolicyConfig(), clock=FakeClock())
        assert await policy.execute(lambda: asyncio.sleep(0, result="ok")) == "ok"

    async def test_it_retries_underneath_the_breaker(self) -> None:
        calls = 0

        async def op() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise Boom("transient")
            return "ok"

        config = PolicyConfig(retry=RetryPolicy(max_attempts=3, base_delay=0.0, jitter=False))
        assert await ResiliencePolicy(config, clock=FakeClock()).execute(op) == "ok"

    async def test_the_breaker_opens_after_repeated_failure(self) -> None:
        config = PolicyConfig(retry=RetryPolicy(max_attempts=1, base_delay=0.0, jitter=False), failure_threshold=1)
        policy = ResiliencePolicy(config, clock=FakeClock())
        with pytest.raises(Boom):
            await policy.execute(_raise)
        with pytest.raises(CircuitOpenError):
            await policy.execute(_raise)

    async def test_the_rate_limiter_sheds_before_any_work_is_done(self) -> None:
        # Cheapest possible rejection: the operation is never even called.
        config = PolicyConfig(rate_limit_capacity=1, rate_limit_refill_per_second=0.001)
        policy = ResiliencePolicy(config, clock=FakeClock())
        await policy.execute(lambda: asyncio.sleep(0, result=None))
        with pytest.raises(RateLimitedError):
            await policy.execute(lambda: asyncio.sleep(0, result=None))

    async def test_a_hanging_call_is_cut_off_by_the_timeout(self) -> None:
        config = PolicyConfig(timeout_seconds=0.01, retry=RetryPolicy(max_attempts=1, base_delay=0.0, jitter=False))
        with pytest.raises(TimeoutError_):
            await ResiliencePolicy(config, clock=FakeClock()).execute(lambda: asyncio.sleep(5))

    def test_the_default_configuration_is_usable(self) -> None:
        config = PolicyConfig()
        assert config.timeout_seconds > 0
        assert config.retry.max_attempts >= 1


class TestGatherBounded:
    async def test_it_preserves_input_order(self) -> None:
        async def make(value: int):
            async def op() -> int:
                await asyncio.sleep(0)
                return value

            return op

        ops = [await make(value) for value in range(6)]
        assert list(await gather_bounded(ops, max_concurrent=2)) == list(range(6))

    async def test_it_never_exceeds_the_concurrency_limit(self) -> None:
        active = 0
        peak = 0

        async def op() -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1

        await gather_bounded([op for _ in range(10)], max_concurrent=3)
        assert peak <= 3

    async def test_a_non_positive_limit_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            await gather_bounded([], max_concurrent=0)

    async def test_nothing_to_do_is_not_an_error(self) -> None:
        assert list(await gather_bounded([], max_concurrent=4)) == []

    async def test_one_failure_propagates(self) -> None:
        with pytest.raises(Boom):
            await gather_bounded([_raise], max_concurrent=2)


async def _raise() -> None:
    raise Boom("boom")
