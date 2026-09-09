"""Model-degradation experiment (section 26).

One candidate model's quality/latency/failure rate worsens progressively
over a sequential request stream. Uses `evaluate_policy_sequential` so the
health tracker actually observes degrading outcomes in real time and the
policy can react (or fail to). Compares NeuralRoute (health-aware utility)
against the static-rule baseline (health-blind).
"""

from __future__ import annotations

import random

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.evaluation.harness import evaluate_policy_sequential
from neuralroute.experiments.scenarios.common import build_and_train
from neuralroute.routing.baselines import StaticRuleRouter
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.outcome import run_outcome
from neuralroute.simulation.workload import default_workload, generate_requests

_TARGET_MODEL = "local-balanced"
_MAX_FAILURE_MULTIPLIER = 12.0
_MAX_LATENCY_MULTIPLIER = 3.0
_MAX_QUALITY_SHIFT = -0.45


def _build_degrading_ground_truth(scenario, requests, seed):
    ground_truth_by_step = {}
    n = len(requests)
    for i, req in enumerate(requests):
        progress = i / max(1, n - 1)
        row = {}
        for model_id, profile in scenario.profiles.items():
            rng = random.Random(f"degrade:{seed}:{req.request_id}:{model_id}")
            if model_id == _TARGET_MODEL:
                outcome = run_outcome(
                    profile,
                    req,
                    rng,
                    failure_multiplier=1.0 + progress * (_MAX_FAILURE_MULTIPLIER - 1.0),
                    latency_multiplier=1.0 + progress * (_MAX_LATENCY_MULTIPLIER - 1.0),
                    quality_shift=progress * _MAX_QUALITY_SHIFT,
                )
            else:
                outcome = run_outcome(profile, req, rng)
            row[model_id] = (outcome.quality, outcome.cost_usd, outcome.latency_s, outcome.success)
        ground_truth_by_step[req.request_id] = row
    return ground_truth_by_step


def _half_split_stats(rows, half: str):
    n = len(rows)
    subset = rows[: n // 2] if half == "first" else rows[n // 2 :]
    if not subset:
        return {}
    target_share = sum(1 for r in subset if r.selected_model == _TARGET_MODEL) / len(subset)
    success_rate = sum(1 for r in subset if r.success) / len(subset)
    mean_quality = sum(r.quality for r in subset) / len(subset)
    return {
        "target_model_share": target_share,
        "success_rate": success_rate,
        "mean_quality": mean_quality,
    }


def run(seed: int = 42, n_requests: int = 3000, eval_requests: int = 800) -> dict:
    scenario = build_and_train(n_requests=n_requests, seed=seed)
    stream_requests = generate_requests(default_workload(), eval_requests, seed=seed + 5555)
    requests_by_id = {r.request_id: r for r in stream_requests}
    ordered_ids = [r.request_id for r in stream_requests]
    ground_truth = _build_degrading_ground_truth(scenario, stream_requests, seed)

    results = {}
    for policy in (
        NeuralRoutePolicy(scenario.model, RouterPolicyConfig(policy_name="neuralroute")),
        StaticRuleRouter(),
    ):
        rows = evaluate_policy_sequential(
            policy, ordered_ids, requests_by_id, ground_truth, scenario.profiles
        )
        results[policy.name] = {
            "first_half": _half_split_stats(rows, "first"),
            "second_half": _half_split_stats(rows, "second"),
        }

    return {
        "target_model": _TARGET_MODEL,
        "max_failure_multiplier": _MAX_FAILURE_MULTIPLIER,
        "max_latency_multiplier": _MAX_LATENCY_MULTIPLIER,
        "max_quality_shift": _MAX_QUALITY_SHIFT,
        "results": results,
        "dataset_version": scenario.dataset.version,
    }
