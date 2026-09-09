"""Outage experiment (section 28): one candidate model fails on ~every
request for a contiguous window in the middle of the stream, then recovers.
Measures failed-request count, fallback rate, and how quickly each policy's
traffic share to the outaged model drops once the outage begins / recovers.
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
_OUTAGE_START_FRAC = 0.35
_OUTAGE_END_FRAC = 0.65
_OUTAGE_FAILURE_MULTIPLIER = 5000.0  # effectively 100% failure while active


def _build_outage_ground_truth(scenario, requests, seed):
    ground_truth_by_step = {}
    n = len(requests)
    segment_of: dict[str, str] = {}
    for i, req in enumerate(requests):
        frac = i / max(1, n - 1)
        in_outage = _OUTAGE_START_FRAC <= frac <= _OUTAGE_END_FRAC
        segment_of[req.request_id] = (
            "during_outage"
            if in_outage
            else ("pre_outage" if frac < _OUTAGE_START_FRAC else "post_recovery")
        )
        row = {}
        for model_id, profile in scenario.profiles.items():
            rng = random.Random(f"outage:{seed}:{req.request_id}:{model_id}")
            failure_multiplier = (
                _OUTAGE_FAILURE_MULTIPLIER if (in_outage and model_id == _TARGET_MODEL) else 1.0
            )
            outcome = run_outcome(profile, req, rng, failure_multiplier=failure_multiplier)
            row[model_id] = (outcome.quality, outcome.cost_usd, outcome.latency_s, outcome.success)
        ground_truth_by_step[req.request_id] = row
    return ground_truth_by_step, segment_of


def _segment_stats(rows, segment_of, segment_name):
    subset = [r for r in rows if segment_of[r.request_id] == segment_name]
    if not subset:
        return {}
    return {
        "n": len(subset),
        "target_model_share": sum(1 for r in subset if r.selected_model == _TARGET_MODEL)
        / len(subset),
        "success_rate": sum(1 for r in subset if r.success) / len(subset),
        "failed_requests": sum(1 for r in subset if not r.success),
        "fallback_rate": sum(1 for r in subset if r.fallback_triggered) / len(subset),
        "mean_quality": sum(r.quality for r in subset) / len(subset),
    }


def run(seed: int = 42, n_requests: int = 3000, eval_requests: int = 900) -> dict:
    scenario = build_and_train(n_requests=n_requests, seed=seed)
    stream_requests = generate_requests(default_workload(), eval_requests, seed=seed + 7777)
    requests_by_id = {r.request_id: r for r in stream_requests}
    ordered_ids = [r.request_id for r in stream_requests]
    ground_truth, segment_of = _build_outage_ground_truth(scenario, stream_requests, seed)

    results = {}
    for policy in (
        NeuralRoutePolicy(scenario.model, RouterPolicyConfig(policy_name="neuralroute")),
        StaticRuleRouter(),
    ):
        rows = evaluate_policy_sequential(
            policy, ordered_ids, requests_by_id, ground_truth, scenario.profiles, health_window=20
        )
        results[policy.name] = {
            seg: _segment_stats(rows, segment_of, seg)
            for seg in ("pre_outage", "during_outage", "post_recovery")
        }

    return {
        "target_model": _TARGET_MODEL,
        "outage_window_frac": [_OUTAGE_START_FRAC, _OUTAGE_END_FRAC],
        "results": results,
        "dataset_version": scenario.dataset.version,
    }
