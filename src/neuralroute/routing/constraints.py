"""Constraint eligibility filtering, shared by every routing policy.

A model that fails a hard constraint is never eligible for selection,
regardless of policy — this is what guarantees NeuralRoute "does not silently
violate constraints" (section 15).
"""

from __future__ import annotations

from neuralroute.config.routing_config import RoutingConstraints
from neuralroute.inference.health import HealthSnapshot
from neuralroute.simulation.model_profiles import ModelProfile

# A circuit that has been open for this many consecutive checks is treated
# as ineligible even if constraints don't explicitly block it.
_OPEN_CIRCUIT_EXCLUSION_REASON = "circuit_open"


def eligibility_reason(
    profile: ModelProfile,
    constraints: RoutingConstraints,
    health: HealthSnapshot | None,
    *,
    estimated_cost_usd: float | None = None,
    estimated_latency_s: float | None = None,
    predicted_quality: float | None = None,
) -> str | None:
    """Returns None if `profile` is eligible, else a short exclusion reason."""

    if profile.model_id in constraints.blocked_models:
        return "blocked_model"
    if (
        constraints.allowed_models is not None
        and profile.model_id not in constraints.allowed_models
    ):
        return "not_in_allowed_models"
    if health is not None and health.is_open:
        return _OPEN_CIRCUIT_EXCLUSION_REASON
    if (
        constraints.max_cost_usd is not None
        and estimated_cost_usd is not None
        and estimated_cost_usd > constraints.max_cost_usd
    ):
        return "exceeds_max_cost"
    if (
        constraints.max_latency_s is not None
        and estimated_latency_s is not None
        and estimated_latency_s > constraints.max_latency_s
    ):
        return "exceeds_max_latency"
    if (
        constraints.min_expected_quality is not None
        and predicted_quality is not None
        and predicted_quality < constraints.min_expected_quality
    ):
        return "below_min_quality"
    return None
