"""Property-based tests (Hypothesis) for routing invariants (section 39)."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from neuralroute.config.routing_config import RouterPolicyConfig, RoutingConstraints, UtilityWeights
from neuralroute.routing.baselines import (
    CheapestRouter,
    FastestRouter,
    RandomRouter,
    StaticRuleRouter,
)
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.model_profiles import default_profiles
from neuralroute.simulation.types import SimulatedRequest, TaskType

_PROFILES = default_profiles()

_requests = st.builds(
    SimulatedRequest,
    request_id=st.uuids().map(str),
    task_type=st.sampled_from(list(TaskType)),
    difficulty=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    length_tokens=st.integers(min_value=1, max_value=5000),
    requires_structured_output=st.booleans(),
    ambiguity=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    multi_step=st.booleans(),
    num_instructions=st.integers(min_value=0, max_value=20),
    requested_output_tokens=st.integers(min_value=1, max_value=2000),
    domain=st.sampled_from(["engineering", "finance", "support", "general"]),
)


def _context(blocked=()):
    return RoutingContext(
        candidates=tuple(_PROFILES.values()),
        constraints=RoutingConstraints(blocked_models=tuple(blocked)),
        utility_weights=UtilityWeights(),
    )


@given(request=_requests)
@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_baseline_policies_never_select_outside_candidate_set(request, small_model):
    for policy in (RandomRouter(), CheapestRouter(), FastestRouter(), StaticRuleRouter()):
        decision = policy.decide(request, _context())
        if decision.selected_model is not None:
            assert decision.selected_model in _PROFILES


@given(request=_requests)
@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_neuralroute_never_selects_blocked_model(request, small_model):
    policy = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    decision = policy.decide(request, _context(blocked=("local-strong",)))
    assert decision.selected_model != "local-strong"


@given(request=_requests)
@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_neuralroute_selection_always_within_candidate_set(request, small_model):
    policy = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    decision = policy.decide(request, _context())
    if decision.selected_model is not None:
        assert decision.selected_model in _PROFILES


@given(request=_requests, max_cost=st.floats(min_value=0.0001, max_value=0.001, allow_nan=False))
@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_neuralroute_respects_max_cost_constraint(request, max_cost, small_model):
    context = RoutingContext(
        candidates=tuple(_PROFILES.values()),
        constraints=RoutingConstraints(max_cost_usd=max_cost),
        utility_weights=UtilityWeights(),
    )
    policy = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    decision = policy.decide(request, context)
    if decision.selected_model is not None:
        from neuralroute.simulation.outcome import expected_cost_latency

        cost, _ = expected_cost_latency(_PROFILES[decision.selected_model], request)
        assert cost <= max_cost + 1e-9


@given(request=_requests)
@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_no_eligible_candidates_yields_none_selection_not_crash(request):
    context = RoutingContext(
        candidates=tuple(_PROFILES.values()),
        constraints=RoutingConstraints(blocked_models=tuple(_PROFILES.keys())),
        utility_weights=UtilityWeights(),
    )
    for policy in (RandomRouter(), CheapestRouter(), FastestRouter(), StaticRuleRouter()):
        decision = policy.decide(request, context)
        assert decision.selected_model is None
        assert decision.fallback_triggered is True


@given(request=_requests)
@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_deterministic_seed_gives_reproducible_decision(request, small_model):
    policy_a = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    policy_b = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    d1 = policy_a.decide(request, _context())
    d2 = policy_b.decide(request, _context())
    assert d1.selected_model == d2.selected_model
    assert d1.confidence == d2.confidence
