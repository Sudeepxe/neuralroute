"""The routing utility function (see ADR-001 and section 7 of the design).

utility = quality - lambda_cost * cost - lambda_latency * latency_s
                   - lambda_failure * failure_probability

This is deliberately linear and documented so its trade-offs are auditable;
`UtilityWeights` is part of every experiment's recorded configuration.
"""

from __future__ import annotations

from neuralroute.config.routing_config import UtilityWeights


def compute_utility(
    quality: float,
    cost_usd: float,
    latency_s: float,
    failure_probability: float,
    weights: UtilityWeights,
) -> float:
    return (
        quality
        - weights.lambda_cost * cost_usd
        - weights.lambda_latency * latency_s
        - weights.lambda_failure * failure_probability
    )
