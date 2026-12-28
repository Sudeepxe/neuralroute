"""Checks that the committed experiments do not cover, for the README and report.

    python docs/research/supplementary_checks.py

1. Reference policies: "always use the strongest model", "pick by the simulator's own
   formulas" and NeuralRoute without its confidence gate, over ten seeds.
2. Recovery: how long NeuralRoute avoids a model after its outage ends.
3. Decisions: what the trained router picks for example requests.

Uses the package unchanged and writes supplementary_checks.json next to this file.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from neuralroute.config.routing_config import RouterPolicyConfig, RoutingConstraints, UtilityWeights
from neuralroute.evaluation.harness import (
    evaluate_policy,
    evaluate_policy_sequential,
    rows_to_frame,
)
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.evaluation.statistics import paired_comparison
from neuralroute.experiments.scenarios.common import TrainedScenario, build_and_train
from neuralroute.features.extractor import FeatureExtractor
from neuralroute.models.router_model import QualityPrediction
from neuralroute.routing.baselines import StaticRuleRouter, _ArgBestRouter
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.outcome import run_outcome
from neuralroute.simulation.types import SimulatedRequest, TaskType
from neuralroute.simulation.workload import default_workload, generate_requests

SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)
OUT = Path(__file__).with_suffix(".json")


class AlwaysStrong(_ArgBestRouter):
    name = "always_strong"

    def _key(self, score):
        return score.model_id != "local-strong"


class SimulatorFormula(_ArgBestRouter):
    """Best expected utility from the simulator's noise-free quality formula."""

    name = "simulator_formula"

    def _key(self, score):
        return -score.utility


class BatchedModel:
    """Same predictions as RouterModel, computed in one batch per tree for speed."""

    def __init__(self, model, requests):
        X = FeatureExtractor().batch_to_array(requests)
        self.known_model_ids = model.known_model_ids
        self._cache = {}
        for model_id in self.known_model_ids:
            trees = np.array([t.predict(X) for t in model._estimators[model_id].estimators_])
            for x, votes in zip(X, trees.T, strict=True):
                self._cache[model_id, x.tobytes()] = QualityPrediction(
                    mean=float(np.clip(votes.mean(), 0.0, 1.0)), std=float(votes.std())
                )

    def predict(self, model_id, x):
        return self._cache[model_id, x.tobytes()]


def neural(model, requests, name="neuralroute", threshold=0.4) -> NeuralRoutePolicy:
    config = RouterPolicyConfig(policy_name=name, confidence_threshold=threshold)
    return NeuralRoutePolicy(BatchedModel(model, requests), config)


def reference_policies(scenario: TrainedScenario) -> dict:
    test = scenario.split.test
    requests = [scenario.dataset.requests[i] for i in test["request_id"].unique()]
    rows = []
    for policy in (
        neural(scenario.model, requests),
        neural(scenario.model, requests, "neuralroute_no_gate", 0.0),
        StaticRuleRouter(),
        AlwaysStrong(),
        SimulatorFormula(),
    ):
        rows += evaluate_policy(policy, test, scenario.dataset.requests, scenario.profiles)
    frame = rows_to_frame(rows)
    policies = {}
    for name in frame["policy_name"].unique():
        m = compute_policy_metrics(frame, name)
        policies[name] = {
            "mean_quality": m.mean_quality,
            "mean_cost_usd": m.mean_cost_usd,
            "mean_regret": m.mean_regret,
        }
    versus = {}
    for other in ("always_strong", "neuralroute_no_gate"):
        for metric in ("quality", "cost_usd", "regret"):
            c = paired_comparison(frame, metric, "neuralroute", other)
            versus[f"{metric}_minus_{other}"] = [c.mean_diff, c.ci_low, c.ci_high]
    return {"n_test_requests": len(requests), "policies": policies, "neuralroute_diff_ci95": versus}


def recovery(scenario: TrainedScenario, n: int = 3900, start: int = 315, end: int = 585) -> dict:
    """The outage experiment's timeline, followed by 3,000 more healthy requests."""
    target = "local-balanced"
    requests = generate_requests(default_workload(), n, seed=42 + 7777)
    truth = {}
    for i, request in enumerate(requests):
        truth[request.request_id] = {}
        for model_id, profile in scenario.profiles.items():
            down = model_id == target and start <= i < end
            o = run_outcome(
                profile,
                request,
                random.Random(f"outage:42:{request.request_id}:{model_id}"),
                failure_multiplier=5000.0 if down else 1.0,
            )
            truth[request.request_id][model_id] = (o.quality, o.cost_usd, o.latency_s, o.success)
    share = {}
    for policy in (neural(scenario.model, requests), StaticRuleRouter()):
        rows = evaluate_policy_sequential(
            policy,
            [r.request_id for r in requests],
            {r.request_id: r for r in requests},
            truth,
            scenario.profiles,
            health_window=20,
        )
        picked = [r.selected_model == target for r in rows]
        share[policy.name] = [sum(picked[i : i + 300]) / 300 for i in range(0, n, 300)]
    return {"outage_requests": [start, end], "bin_size": 300, "target_model_share": share}


def decisions(scenario: TrainedScenario) -> dict:
    def request(task: str, difficulty: float, length: int = 200) -> SimulatedRequest:
        # Same fixed fields as `neuralroute route`.
        return SimulatedRequest(
            request_id="example",
            task_type=TaskType(task),
            difficulty=difficulty,
            length_tokens=length,
            requires_structured_output=False,
            ambiguity=0.2,
            multi_step=False,
            num_instructions=1,
            requested_output_tokens=180,
            domain="general",
        )

    context = RoutingContext(
        candidates=tuple(scenario.profiles.values()),
        constraints=RoutingConstraints(),
        utility_weights=UtilityWeights(),
    )
    examples = [("code", 0.8, 200), ("qa", 0.05, 200), ("summarization", 0.0, 3000)]
    grid = [i / 20 for i in range(21)]
    all_requests = [request(*e) for e in examples]
    all_requests += [request(t.value, d) for t in TaskType for d in grid]
    policy = neural(scenario.model, all_requests)
    shown = []
    for task, difficulty, length in examples:
        d = policy.decide(request(task, difficulty, length), context)
        shown.append(
            {
                "task": task,
                "difficulty": difficulty,
                "length_tokens": length,
                "selected": d.selected_model,
                "confidence": d.confidence,
                "utility": {c.model_id: c.utility for c in d.candidates},
            }
        )
    table = {}
    for task in TaskType:
        made = [policy.decide(request(task.value, x), context) for x in grid]
        table[task.value] = [[d.selected_model, d.fallback_triggered] for d in made]
    return {"examples": shown, "difficulty_grid": grid, "map": table}


def main() -> None:
    by_seed = {}
    for seed in SEEDS:
        by_seed[seed] = reference_policies(build_and_train(n_requests=4000, seed=seed))
        print(f"seed {seed} done", flush=True)
    result = {
        "reference_policies_by_seed": by_seed,
        "recovery": recovery(build_and_train(n_requests=3000, seed=42)),
        "decisions": decisions(build_and_train(n_requests=4000, seed=42)),
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
