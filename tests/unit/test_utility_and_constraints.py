from __future__ import annotations

from neuralroute.config.routing_config import RoutingConstraints, UtilityWeights
from neuralroute.routing.constraints import eligibility_reason
from neuralroute.routing.utility import compute_utility
from neuralroute.simulation.model_profiles import default_profiles


def test_utility_decreases_with_cost():
    w = UtilityWeights()
    high = compute_utility(0.8, 0.001, 0.1, 0.0, w)
    low = compute_utility(0.8, 0.5, 0.1, 0.0, w)
    assert high > low


def test_utility_decreases_with_latency():
    w = UtilityWeights()
    fast = compute_utility(0.8, 0.01, 0.1, 0.0, w)
    slow = compute_utility(0.8, 0.01, 10.0, 0.0, w)
    assert fast > slow


def test_utility_decreases_with_failure_probability():
    w = UtilityWeights()
    reliable = compute_utility(0.8, 0.01, 0.1, 0.0, w)
    unreliable = compute_utility(0.8, 0.01, 0.1, 0.9, w)
    assert reliable > unreliable


def test_blocked_model_is_never_eligible():
    profile = default_profiles()["local-cheap"]
    constraints = RoutingConstraints(blocked_models=("local-cheap",))
    reason = eligibility_reason(profile, constraints, None)
    assert reason == "blocked_model"


def test_allowed_models_restricts_eligibility():
    profile = default_profiles()["local-cheap"]
    constraints = RoutingConstraints(allowed_models=("local-strong",))
    reason = eligibility_reason(profile, constraints, None)
    assert reason == "not_in_allowed_models"


def test_max_cost_constraint_excludes_expensive_candidate():
    profile = default_profiles()["local-strong"]
    constraints = RoutingConstraints(max_cost_usd=0.0001)
    reason = eligibility_reason(profile, constraints, None, estimated_cost_usd=0.05)
    assert reason == "exceeds_max_cost"


def test_max_latency_constraint_excludes_slow_candidate():
    profile = default_profiles()["local-strong"]
    constraints = RoutingConstraints(max_latency_s=0.1)
    reason = eligibility_reason(profile, constraints, None, estimated_latency_s=2.0)
    assert reason == "exceeds_max_latency"


def test_min_quality_constraint_excludes_low_quality_candidate():
    profile = default_profiles()["local-cheap"]
    constraints = RoutingConstraints(min_expected_quality=0.9)
    reason = eligibility_reason(profile, constraints, None, predicted_quality=0.3)
    assert reason == "below_min_quality"


def test_eligible_candidate_has_no_exclusion_reason():
    profile = default_profiles()["local-balanced"]
    reason = eligibility_reason(
        profile,
        RoutingConstraints(),
        None,
        estimated_cost_usd=0.001,
        estimated_latency_s=0.5,
        predicted_quality=0.7,
    )
    assert reason is None
