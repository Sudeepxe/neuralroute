from __future__ import annotations

import pytest

from neuralroute.inference.health import (
    CircuitBreaker,
    CircuitState,
    HealthRegistry,
    ModelHealthTracker,
)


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
    clock["t"] += 9.9  # just under the doubled cooldown (10s)
    assert cb.state == CircuitState.OPEN
    clock["t"] += 0.2
    assert cb.state == CircuitState.HALF_OPEN


def test_first_cooldown_is_the_configured_one():
    clock = {"t": 0.0}
    cb = CircuitBreaker("m", failure_threshold=2, cooldown_s=5.0, clock=lambda: clock["t"])
    cb.record_failure()
    cb.record_failure()
    clock["t"] = 4.9
    assert cb.state == CircuitState.OPEN
    clock["t"] = 5.0
    assert cb.state == CircuitState.HALF_OPEN


def test_cooldown_doubles_per_failed_probe_up_to_the_maximum():
    clock = {"t": 0.0}
    cb = CircuitBreaker(
        "m", failure_threshold=1, cooldown_s=5.0, max_cooldown_s=30.0, clock=lambda: clock["t"]
    )
    cb.record_failure()
    for expected in (5.0, 10.0, 20.0, 30.0, 30.0):
        clock["t"] += expected - 0.1
        assert cb.state == CircuitState.OPEN
        clock["t"] += 0.2
        assert cb.allow_request()
        cb.record_failure()


def test_failures_while_open_do_not_extend_the_wait():
    clock = {"t": 0.0}
    cb = CircuitBreaker("m", failure_threshold=2, cooldown_s=5.0, clock=lambda: clock["t"])
    for _ in range(4):
        cb.record_failure()
    clock["t"] = 5.0
    assert cb.state == CircuitState.HALF_OPEN


def test_a_released_probe_can_be_used_again():
    clock = {"t": 0.0}
    cb = CircuitBreaker("m", failure_threshold=1, cooldown_s=5.0, clock=lambda: clock["t"])
    cb.record_failure()
    clock["t"] = 5.0
    assert cb.allow_request()
    assert not cb.allow_request()
    cb.release_probe()
    assert cb.allow_request()


def test_health_tracker_error_rate_and_snapshot():
    tracker = ModelHealthTracker("m", window_size=10)
    for _ in range(7):
        tracker.record(success=True, latency_s=0.1)
    for _ in range(3):
        tracker.record(success=False, latency_s=0.1)
    snap = tracker.snapshot()
    assert snap.window_size == 10
    assert abs(snap.error_rate - 0.3) < 1e-9


@pytest.mark.parametrize(("max_age_s", "expected_errors"), [(None, 5), (60.0, 0)])
def test_old_failures_are_forgotten_only_with_an_age_limit(max_age_s, expected_errors):
    clock = {"t": 0.0}
    registry = HealthRegistry(clock=lambda: clock["t"], max_age_s=max_age_s)
    for _ in range(5):
        registry.get("m").record(success=False, latency_s=1.0)
    clock["t"] = 60.0
    assert registry.get("m").snapshot().failure_count == 5
    clock["t"] = 60.1
    assert registry.get("m").snapshot().failure_count == expected_errors
