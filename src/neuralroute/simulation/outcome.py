"""Executes a `SimulatedRequest` against a `ModelProfile` to produce an
`Outcome`. This is the single source of truth for simulated model behavior —
every quality/latency/cost/failure number reported anywhere in NeuralRoute's
evidence traces back to this function.
"""

from __future__ import annotations

import random

from neuralroute.simulation.model_profiles import ModelProfile
from neuralroute.simulation.types import Outcome, SimulatedRequest

_STRUCTURED_PENALTY = 0.06  # applied to weaker tiers when structured output is required
_AMBIGUITY_PENALTY_SCALE = 0.15
_MULTI_STEP_PENALTY = {"cheap": 0.10, "balanced": 0.04, "strong": 0.01}


def expected_quality(profile: ModelProfile, request: SimulatedRequest) -> float:
    """Noise-free expected quality, used by policies that estimate quality
    from a static profile rather than a learned model (baselines, and as the
    deterministic ground-truth prior the Oracle policy departs from)."""

    quality = profile.quality_for(request.task_type)
    quality -= profile.difficulty_sensitivity * request.difficulty
    quality -= _AMBIGUITY_PENALTY_SCALE * request.ambiguity * profile.difficulty_sensitivity
    if request.multi_step:
        quality -= _MULTI_STEP_PENALTY[profile.tier]
    if request.requires_structured_output and profile.tier == "cheap":
        quality -= _STRUCTURED_PENALTY
    return min(1.0, max(0.0, quality))


def expected_cost_latency(profile: ModelProfile, request: SimulatedRequest) -> tuple[float, float]:
    """Noise-free expected (cost_usd, latency_s) for a candidate/request pair."""

    total_tokens = request.length_tokens + request.requested_output_tokens
    latency = profile.latency_base_s + profile.latency_per_token_s * total_tokens
    cost = (request.length_tokens / 1000) * profile.cost_per_1k_input
    cost += (request.requested_output_tokens / 1000) * profile.cost_per_1k_output
    return cost, latency


def run_outcome(
    profile: ModelProfile,
    request: SimulatedRequest,
    rng: random.Random,
    *,
    failure_multiplier: float = 1.0,
    latency_multiplier: float = 1.0,
    quality_shift: float = 0.0,
) -> Outcome:
    """`failure_multiplier`, `latency_multiplier`, and `quality_shift` let
    scenario experiments (degradation, outage, price shift) perturb a
    profile's runtime behavior without mutating the shared profile object.
    """

    total_tokens = request.length_tokens + request.requested_output_tokens

    timeout_roll = rng.random()
    if timeout_roll < profile.timeout_prob * failure_multiplier:
        return Outcome(
            model_id=profile.model_id,
            success=False,
            failure_reason="timeout",
            quality=0.0,
            latency_s=profile.latency_base_s + profile.latency_per_token_s * total_tokens * 4,
            input_tokens=request.length_tokens,
            output_tokens=0,
            cost_usd=(request.length_tokens / 1000) * profile.cost_per_1k_input,
            timed_out=True,
        )

    failure_roll = rng.random()
    if failure_roll < profile.base_failure_prob * failure_multiplier:
        return Outcome(
            model_id=profile.model_id,
            success=False,
            failure_reason="provider_error",
            quality=0.0,
            latency_s=max(0.01, rng.gauss(profile.latency_base_s, profile.latency_jitter_std)),
            input_tokens=request.length_tokens,
            output_tokens=0,
            cost_usd=(request.length_tokens / 1000) * profile.cost_per_1k_input,
            timed_out=False,
        )

    base_quality = profile.quality_for(request.task_type)
    quality = base_quality - profile.difficulty_sensitivity * request.difficulty
    quality -= _AMBIGUITY_PENALTY_SCALE * request.ambiguity * profile.difficulty_sensitivity
    if request.multi_step:
        quality -= _MULTI_STEP_PENALTY[profile.tier]
    if request.requires_structured_output and profile.tier == "cheap":
        quality -= _STRUCTURED_PENALTY
    quality += quality_shift
    quality += rng.gauss(0.0, profile.quality_noise_std)
    quality = min(1.0, max(0.0, quality))

    latency = profile.latency_base_s + profile.latency_per_token_s * total_tokens
    latency += abs(rng.gauss(0.0, profile.latency_jitter_std))
    latency *= latency_multiplier
    latency = max(0.01, latency)

    output_tokens = request.requested_output_tokens
    cost = (request.length_tokens / 1000) * profile.cost_per_1k_input
    cost += (output_tokens / 1000) * profile.cost_per_1k_output

    return Outcome(
        model_id=profile.model_id,
        success=True,
        failure_reason=None,
        quality=quality,
        latency_s=latency,
        input_tokens=request.length_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        timed_out=False,
    )
