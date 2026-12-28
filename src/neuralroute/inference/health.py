"""Model health tracking and a circuit breaker.

Health is a bounded sliding window (deque) of recent outcomes per model.
`CircuitBreaker` implements the standard closed -> open -> half-open state
machine so that a persistently failing candidate model is temporarily
removed from routing eligibility rather than retried forever.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class HealthSnapshot:
    model_id: str
    window_size: int
    success_count: int
    failure_count: int
    error_rate: float
    p50_latency_s: float
    p95_latency_s: float
    is_open: bool


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Per-model circuit breaker.

    Opens after `failure_threshold` consecutive failures. Stays open for
    `cooldown_s`, then allows a single half-open probe; a successful probe
    closes the circuit, a failed probe reopens it (and doubles the cooldown,
    up to `max_cooldown_s`, to avoid hammering a still-broken dependency).
    Failures that arrive while the circuit is already open, such as the last
    retries of the call that opened it, do not extend the wait.
    """

    def __init__(
        self,
        model_id: str,
        failure_threshold: int = 5,
        cooldown_s: float = 5.0,
        max_cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """`clock` defaults to wall-clock time (real online serving), but is
        injectable so offline/batch evaluation — which processes thousands
        of requests with no real time elapsing between them — can supply a
        synthetic, monotonically-advancing clock instead. Without this, a
        circuit opened during a fast offline run would never reach
        half-open, and recovery could never be observed or measured."""
        self.model_id = model_id
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.max_cooldown_s = max_cooldown_s
        self._clock = clock
        self._current_cooldown = cooldown_s
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self._current_cooldown
        ):
            return CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> bool:
        state = self.state
        if state == CircuitState.CLOSED:
            return True
        if state == CircuitState.HALF_OPEN and not self._half_open_probe_in_flight:
            self._half_open_probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._current_cooldown = self.cooldown_s
        self._state = CircuitState.CLOSED
        self._opened_at = None
        self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        self._half_open_probe_in_flight = False
        self._consecutive_failures += 1
        state = self.state
        if state == CircuitState.HALF_OPEN:
            self._current_cooldown = min(self._current_cooldown * 2, self.max_cooldown_s)
            self._open()
        elif state == CircuitState.CLOSED and self._consecutive_failures >= self.failure_threshold:
            self._open()

    def release_probe(self) -> None:
        """Give back a half-open probe whose call ended without a verdict on
        the model, for example because the caller gave up first. Without this
        the circuit would wait forever for a probe that never reports."""
        self._half_open_probe_in_flight = False

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()


class ModelHealthTracker:
    """Sliding-window health tracker for one candidate model.

    The window always holds at most `window_size` calls. With `max_age_s` set,
    calls older than that are forgotten too. A router that stops choosing a
    failing model adds no new calls to its window, so without an age limit the
    old failures count against the model until it is chosen again.
    """

    def __init__(
        self,
        model_id: str,
        window_size: int = 100,
        clock: Callable[[], float] = time.monotonic,
        cooldown_s: float = 5.0,
        max_age_s: float | None = None,
    ):
        self.model_id = model_id
        self.window_size = window_size
        self.max_age_s = max_age_s
        self._clock = clock
        # (recorded_at, success, latency_s), oldest first.
        self._calls: deque[tuple[float, bool, float]] = deque(maxlen=window_size)
        self.circuit = CircuitBreaker(model_id, cooldown_s=cooldown_s, clock=clock)

    def record(self, success: bool, latency_s: float) -> None:
        self._calls.append((self._clock(), success, latency_s))
        if success:
            self.circuit.record_success()
        else:
            self.circuit.record_failure()

    def snapshot(self) -> HealthSnapshot:
        if self.max_age_s is not None:
            oldest_allowed = self._clock() - self.max_age_s
            while self._calls and self._calls[0][0] < oldest_allowed:
                self._calls.popleft()
        n = len(self._calls)
        failures = sum(1 for _, success, _ in self._calls if not success)
        successes = n - failures
        error_rate = failures / n if n else 0.0
        sorted_latencies = sorted(latency for _, _, latency in self._calls)
        p50 = _percentile(sorted_latencies, 0.50)
        p95 = _percentile(sorted_latencies, 0.95)
        return HealthSnapshot(
            model_id=self.model_id,
            window_size=n,
            success_count=successes,
            failure_count=failures,
            error_rate=error_rate,
            p50_latency_s=p50,
            p95_latency_s=p95,
            is_open=self.circuit.state == CircuitState.OPEN,
        )


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[idx]


class HealthRegistry:
    """Owns one `ModelHealthTracker` per known model id."""

    def __init__(
        self,
        window_size: int = 100,
        clock: Callable[[], float] = time.monotonic,
        cooldown_s: float = 5.0,
        max_age_s: float | None = None,
    ):
        self._window_size = window_size
        self._clock = clock
        self._cooldown_s = cooldown_s
        self._max_age_s = max_age_s
        self._trackers: dict[str, ModelHealthTracker] = {}

    def get(self, model_id: str) -> ModelHealthTracker:
        if model_id not in self._trackers:
            self._trackers[model_id] = ModelHealthTracker(
                model_id,
                self._window_size,
                clock=self._clock,
                cooldown_s=self._cooldown_s,
                max_age_s=self._max_age_s,
            )
        return self._trackers[model_id]

    def snapshot_all(self) -> dict[str, HealthSnapshot]:
        return {mid: tracker.snapshot() for mid, tracker in self._trackers.items()}
