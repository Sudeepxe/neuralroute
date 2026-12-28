"""Offline policy evaluation harness.

Runs a `RoutingPolicy` over every request in a dataset split using the
*precomputed ground-truth outcomes already in that split* (i.e. it does not
re-invoke the simulator with fresh randomness) — this is what allows a fair,
reproducible, paired comparison between policies on the exact same requests
and the exact same observed outcomes (section 22).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from neuralroute.config.routing_config import RoutingConstraints, UtilityWeights
from neuralroute.inference.health import HealthSnapshot
from neuralroute.routing.constraints import eligibility_reason
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.policy import RoutingPolicy
from neuralroute.routing.utility import compute_utility
from neuralroute.simulation.model_profiles import ModelProfile
from neuralroute.simulation.types import SimulatedRequest


@dataclass(frozen=True)
class EvaluationRow:
    request_id: str
    policy_name: str
    task_type: str
    difficulty: float
    selected_model: str | None
    quality: float
    cost_usd: float
    latency_s: float
    success: bool
    fallback_triggered: bool
    fallback_reason: str | None
    confidence: float | None
    utility: float
    oracle_utility: float
    regret: float


def _ground_truth_for_request(
    frame: pd.DataFrame, request_id: str
) -> dict[str, tuple[float, float, float, bool]]:
    rows = frame[frame["request_id"] == request_id]
    return {
        r.model_id: (r.quality, r.cost_usd, r.latency_s, bool(r.success)) for r in rows.itertuples()
    }


def evaluate_policy(
    policy: RoutingPolicy,
    split_frame: pd.DataFrame,
    requests: dict[str, SimulatedRequest],
    profiles: dict[str, ModelProfile],
    *,
    constraints: RoutingConstraints | None = None,
    utility_weights: UtilityWeights | None = None,
    health: dict[str, HealthSnapshot] | None = None,
) -> list[EvaluationRow]:
    constraints = constraints or RoutingConstraints()
    utility_weights = utility_weights or UtilityWeights()
    context = RoutingContext(
        candidates=tuple(profiles.values()),
        constraints=constraints,
        utility_weights=utility_weights,
        health=health or {},
    )

    rows: list[EvaluationRow] = []
    for request_id in split_frame["request_id"].unique():
        request = requests[request_id]
        ground_truth = _ground_truth_for_request(split_frame, request_id)

        # Oracle utility: best achievable utility among candidates that are
        # eligible under the *same* constraints, using ground-truth outcomes.
        oracle_candidates = []
        for model_id, profile in profiles.items():
            if model_id not in ground_truth:
                continue
            gt_quality, gt_cost, gt_latency, gt_success = ground_truth[model_id]
            failure_prob = 0.0 if gt_success else 1.0
            reason = eligibility_reason(
                profile,
                constraints,
                context.health_for(model_id),
                estimated_cost_usd=gt_cost,
                estimated_latency_s=gt_latency,
                predicted_quality=gt_quality,
            )
            if reason is None:
                u = compute_utility(gt_quality, gt_cost, gt_latency, failure_prob, utility_weights)
                oracle_candidates.append(u)
        oracle_utility = max(oracle_candidates) if oracle_candidates else 0.0

        decision = policy.decide(request, context)

        if decision.selected_model is not None and decision.selected_model in ground_truth:
            quality, cost, latency, success = ground_truth[decision.selected_model]
            failure_prob = 0.0 if success else 1.0
            actual_utility = compute_utility(quality, cost, latency, failure_prob, utility_weights)
        else:
            quality, cost, latency, success = 0.0, 0.0, 0.0, False
            actual_utility = 0.0

        rows.append(
            EvaluationRow(
                request_id=request_id,
                policy_name=policy.name,
                task_type=request.task_type.value,
                difficulty=request.difficulty,
                selected_model=decision.selected_model,
                quality=quality,
                cost_usd=cost,
                latency_s=latency,
                success=success,
                fallback_triggered=decision.fallback_triggered,
                fallback_reason=decision.fallback_reason,
                confidence=decision.confidence,
                utility=actual_utility,
                oracle_utility=oracle_utility,
                regret=max(0.0, oracle_utility - actual_utility),
            )
        )
    return rows


def rows_to_frame(rows: list[EvaluationRow]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in rows])


def evaluate_policy_sequential(
    policy: RoutingPolicy,
    ordered_request_ids: list[str],
    requests: dict[str, SimulatedRequest],
    ground_truth_by_step: dict[str, dict[str, tuple[float, float, float, bool]]],
    profiles: dict[str, ModelProfile],
    *,
    constraints: RoutingConstraints | None = None,
    utility_weights: UtilityWeights | None = None,
    health_window: int = 30,
    seconds_per_request: float = 1.0,
    circuit_cooldown_s: float = 10.0,
    health_max_age_s: float | None = None,
) -> list[EvaluationRow]:
    """Like `evaluate_policy`, but processes requests **in order**, updating
    a live `ModelHealthTracker` per candidate after every decision and
    feeding the resulting health snapshot into the *next* decision's
    context. This is what lets a policy actually detect and react to
    degradation/outage within a single evaluation run (sections 16, 26, 28)
    — `ground_truth_by_step` allows the caller to vary a model's outcome
    distribution over the course of the run (e.g. inject an outage).

    The circuit breaker's half-open recovery is time-gated, but offline
    evaluation processes requests with no real wall-clock time elapsing
    between them. A synthetic clock (`seconds_per_request` per step) is
    injected into the `HealthRegistry` so a circuit opened mid-run can still
    reach half-open and be observed recovering within the same run.

    The defaults reproduce the published outage and degradation results: a
    first cooldown of 10 seconds and no age limit on the error window. The API
    uses 5 seconds and an age limit instead.
    """
    from neuralroute.inference.health import HealthRegistry

    constraints = constraints or RoutingConstraints()
    utility_weights = utility_weights or UtilityWeights()

    synthetic_clock = {"t": 0.0}

    def _clock() -> float:
        return synthetic_clock["t"]

    registry = HealthRegistry(
        window_size=health_window,
        clock=_clock,
        cooldown_s=circuit_cooldown_s,
        max_age_s=health_max_age_s,
    )

    rows: list[EvaluationRow] = []
    for step_key in ordered_request_ids:
        synthetic_clock["t"] += seconds_per_request
        request = requests[step_key]
        ground_truth = ground_truth_by_step[step_key]

        health_snapshots = {mid: registry.get(mid).snapshot() for mid in profiles}
        context = RoutingContext(
            candidates=tuple(profiles.values()),
            constraints=constraints,
            utility_weights=utility_weights,
            health=health_snapshots,
        )

        oracle_candidates = []
        for model_id, profile in profiles.items():
            if model_id not in ground_truth:
                continue
            gt_quality, gt_cost, gt_latency, gt_success = ground_truth[model_id]
            failure_prob = 0.0 if gt_success else 1.0
            reason = eligibility_reason(
                profile,
                constraints,
                health_snapshots.get(model_id),
                estimated_cost_usd=gt_cost,
                estimated_latency_s=gt_latency,
                predicted_quality=gt_quality,
            )
            if reason is None:
                oracle_candidates.append(
                    compute_utility(gt_quality, gt_cost, gt_latency, failure_prob, utility_weights)
                )
        oracle_utility = max(oracle_candidates) if oracle_candidates else 0.0

        decision = policy.decide(request, context)

        if decision.selected_model is not None and decision.selected_model in ground_truth:
            quality, cost, latency, success = ground_truth[decision.selected_model]
            registry.get(decision.selected_model).record(success=success, latency_s=latency)
            failure_prob = 0.0 if success else 1.0
            actual_utility = compute_utility(quality, cost, latency, failure_prob, utility_weights)
        else:
            quality, cost, latency, success = 0.0, 0.0, 0.0, False
            actual_utility = 0.0

        rows.append(
            EvaluationRow(
                request_id=request.request_id,
                policy_name=policy.name,
                task_type=request.task_type.value,
                difficulty=request.difficulty,
                selected_model=decision.selected_model,
                quality=quality,
                cost_usd=cost,
                latency_s=latency,
                success=success,
                fallback_triggered=decision.fallback_triggered,
                fallback_reason=decision.fallback_reason,
                confidence=decision.confidence,
                utility=actual_utility,
                oracle_utility=oracle_utility,
                regret=max(0.0, oracle_utility - actual_utility),
            )
        )
    return rows
