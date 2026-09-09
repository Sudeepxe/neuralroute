from __future__ import annotations

from neuralroute.inference.health import CircuitBreaker, CircuitState, ModelHealthTracker


def test_circuit_closed_initially():
    cb = CircuitBreaker("m", failure_threshold=3)
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request()


def test_circuit_opens_after_threshold_consecutive_failures():
    cb = CircuitBreaker("m", failure_threshold=3)
    for _ in range(3):
        cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert not cb.allow_request()


def test_circuit_reopens_to_half_open_after_cooldown_with_injected_clock():
    clock = {"t": 0.0}
    cb = CircuitBreaker("m", failure_threshold=2, cooldown_s=5.0, clock=lambda: clock["t"])
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    clock["t"] += 10.0
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request()


def test_successful_half_open_probe_closes_circuit():
    clock = {"t": 0.0}
    cb = CircuitBreaker("m", failure_threshold=2, cooldown_s=5.0, clock=lambda: clock["t"])
    cb.record_failure()
    cb.record_failure()
    clock["t"] += 10.0
    assert cb.allow_request()
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request()


def test_failed_half_open_probe_reopens_and_backs_off():
    clock = {"t": 0.0}
    cb = CircuitBreaker(
        "m", failure_threshold=2, cooldown_s=5.0, max_cooldown_s=60.0, clock=lambda: clock["t"]
    )
    cb.record_failure()
    cb.record_failure()
    clock["t"] += 10.0
    assert cb.allow_request()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    clock["t"] += 10.0  # less than the doubled cooldown (10s)
    assert cb.state == CircuitState.OPEN


def test_health_tracker_error_rate_and_snapshot():
    tracker = ModelHealthTracker("m", window_size=10)
    for _ in range(7):
        tracker.record(success=True, latency_s=0.1)
    for _ in range(3):
        tracker.record(success=False, latency_s=0.1)
    snap = tracker.snapshot()
    assert snap.window_size == 10
    assert abs(snap.error_rate - 0.3) < 1e-9
