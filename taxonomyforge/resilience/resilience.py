"""Composable async resilience primitives.

Each primitive is a **Decorator** over ``Callable[[], Awaitable[T]]``, so they
compose in any order and the composition is itself a primitive. `ResiliencePolicy`
wires the canonical order (Chain of Responsibility):

    rate limit -> bulkhead -> circuit breaker -> retry -> timeout -> operation

Rationale for that order: shed load before spending a permit, spend a permit
before consuming breaker budget, and let each *individual attempt* have its own
timeout so a retry cannot inherit a hung socket.

The clock is injectable, so every test is instant and deterministic - no test in
this repo sleeps in wall-clock time.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Generic, Protocol, TypeVar

T = TypeVar("T")

Operation = Callable[[], Awaitable[T]]


class Clock(Protocol):
    def now(self) -> float: ...


class SystemClock:
    def now(self) -> float:
        return time.monotonic()


class ResilienceError(RuntimeError):
    """Root of the resilience taxonomy; carries a stable `code`."""

    code = "RESILIENCE_ERROR"


class CircuitOpenError(ResilienceError):
    code = "CIRCUIT_OPEN"


class BulkheadFullError(ResilienceError):
    code = "BULKHEAD_FULL"


class RateLimitedError(ResilienceError):
    code = "RATE_LIMITED"


class TimeoutError_(ResilienceError):
    """Wraps `asyncio.TimeoutError` so callers match one taxonomy."""

    code = "TIMEOUT"


async def with_timeout(op: Operation[T], timeout_seconds: float) -> T:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")
    try:
        return await asyncio.wait_for(op(), timeout=timeout_seconds)
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise TimeoutError_(f"operation exceeded {timeout_seconds}s") from exc


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff with full jitter (AWS-style), capped."""

    max_attempts: int = 3
    base_delay: float = 0.05
    max_delay: float = 2.0
    is_retryable: Callable[[BaseException], bool] | None = None
    jitter: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < self.base_delay:
            raise ValueError("invalid backoff bounds")

    def delay_for(self, attempt: int) -> float:
        exponential = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        return random.uniform(0.0, exponential) if self.jitter else exponential


def default_retryable(exc: BaseException) -> bool:
    """Never retry a rejection that is itself a load-shedding signal."""
    return not isinstance(exc, (CircuitOpenError, BulkheadFullError, RateLimitedError))


async def retry(policy: RetryPolicy, op: Operation[T]) -> T:
    predicate = policy.is_retryable or default_retryable
    last: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await op()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last = exc
            if not predicate(exc) or attempt == policy.max_attempts:
                raise
            await asyncio.sleep(policy.delay_for(attempt))
    raise last  # pragma: no cover - unreachable; loop always returns or raises


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Consecutive-failure breaker with a half-open probe.

    Half-open admits exactly one probe; success closes, failure re-opens. That
    prevents a thundering herd from re-killing a recovering dependency.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        open_duration_seconds: float = 10.0,
        clock: Clock | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self._threshold = failure_threshold
        self._open_duration = open_duration_seconds
        self._clock = clock or SystemClock()
        self._failures = 0
        self._state = BreakerState.CLOSED
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._lock = asyncio.Lock()

    def _effective_state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and (self._clock.now() - self._opened_at) >= self._open_duration:
            return BreakerState.HALF_OPEN
        return self._state

    async def state(self) -> BreakerState:
        async with self._lock:
            return self._effective_state()

    async def _admit(self) -> None:
        async with self._lock:
            state = self._effective_state()
            if state is BreakerState.OPEN:
                raise CircuitOpenError("circuit breaker is open")
            if state is BreakerState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError("circuit breaker is half-open; probe already in flight")
                self._probe_in_flight = True
                self._state = BreakerState.HALF_OPEN

    async def _succeed(self) -> None:
        async with self._lock:
            self._failures = 0
            self._state = BreakerState.CLOSED
            self._probe_in_flight = False

    async def _fail(self) -> None:
        async with self._lock:
            self._probe_in_flight = False
            self._failures += 1
            if self._state is BreakerState.HALF_OPEN or self._failures >= self._threshold:
                self._state = BreakerState.OPEN
                self._opened_at = self._clock.now()

    async def execute(self, op: Operation[T]) -> T:
        await self._admit()
        try:
            result = await op()
        except Exception:
            await self._fail()
            raise
        await self._succeed()
        return result


class RateLimiter:
    """Token bucket. `allow` is non-blocking; `acquire` raises when empty."""

    def __init__(self, capacity: int, refill_per_second: float, clock: Clock | None = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be > 0")
        self._capacity = float(capacity)
        self._refill = refill_per_second
        self._clock = clock or SystemClock()
        self._tokens = float(capacity)
        self._last = self._clock.now()
        self._lock = asyncio.Lock()

    async def tokens(self) -> float:
        async with self._lock:
            self._refill_tokens()
            return self._tokens

    def _refill_tokens(self) -> None:
        now = self._clock.now()
        self._tokens = min(self._capacity, self._tokens + (now - self._last) * self._refill)
        self._last = now

    async def allow(self) -> bool:
        async with self._lock:
            self._refill_tokens()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

    async def acquire(self) -> None:
        if not await self.allow():
            raise RateLimitedError("rate limit exceeded")

    async def execute(self, op: Operation[T]) -> T:
        await self.acquire()
        return await op()


class Bulkhead:
    """Bounded concurrency that *rejects* instead of queueing.

    Queueing converts an overload into unbounded latency; rejecting converts it
    into a fast, observable error the caller can shed.
    """

    def __init__(self, max_concurrent: int) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self._max = max_concurrent
        self._in_flight = 0
        self._lock = asyncio.Lock()

    @property
    def capacity(self) -> int:
        return self._max

    async def in_use(self) -> int:
        async with self._lock:
            return self._in_flight

    async def execute(self, op: Operation[T]) -> T:
        async with self._lock:
            if self._in_flight >= self._max:
                raise BulkheadFullError("bulkhead is at capacity")
            self._in_flight += 1
        try:
            return await op()
        finally:
            async with self._lock:
                self._in_flight -= 1


@dataclass(slots=True)
class PolicyConfig:
    timeout_seconds: float = 5.0
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    failure_threshold: int = 5
    open_duration_seconds: float = 10.0
    rate_limit_capacity: int = 100
    rate_limit_refill_per_second: float = 50.0
    bulkhead_max_concurrent: int = 32


class ResiliencePolicy(Generic[T]):
    """The full stack as one reusable object. Generic in the result type."""

    def __init__(self, config: PolicyConfig | None = None, clock: Clock | None = None) -> None:
        self.config = config or PolicyConfig()
        self.breaker = CircuitBreaker(self.config.failure_threshold, self.config.open_duration_seconds, clock)
        self.limiter = RateLimiter(self.config.rate_limit_capacity, self.config.rate_limit_refill_per_second, clock)
        self.bulkhead = Bulkhead(self.config.bulkhead_max_concurrent)

    async def execute(self, op: Operation[T]) -> T:
        async def timed() -> T:
            return await with_timeout(op, self.config.timeout_seconds)

        async def retried() -> T:
            return await retry(self.config.retry, timed)

        async def guarded() -> T:
            return await self.breaker.execute(retried)

        async def bounded() -> T:
            return await self.bulkhead.execute(guarded)

        return await self.limiter.execute(bounded)


async def gather_bounded(
    operations: list[Operation[T]], max_concurrent: int = 16, return_exceptions: bool = False
) -> list[T]:
    """Run operations in parallel under a hard concurrency ceiling.

    Used by the feedback ingestion path so a 100k-record backfill cannot open
    100k concurrent tasks. Complexity: O(n) tasks, O(max_concurrent) live at once.
    """
    if max_concurrent < 1:
        raise ValueError("max_concurrent must be >= 1")
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run(op: Operation[T]) -> T:
        async with semaphore:
            return await op()

    return await asyncio.gather(*(run(op) for op in operations), return_exceptions=return_exceptions)  # type: ignore[return-value]
