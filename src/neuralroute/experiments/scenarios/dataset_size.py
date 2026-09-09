"""Training-data-size experiment (section 24): does the learned router
actually benefit from more data? Trains on 10/25/50/75/100% of a fixed
training split's requests (grouped subsampling, no leakage) and evaluates
every version on the same held-out test split.
"""

from __future__ import annotations

import random

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.experiments.scenarios.common import build_and_train
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.training.train import train_router_model

_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


def run(seed: int = 42, n_requests: int = 4000) -> dict:
    scenario = build_and_train(n_requests=n_requests, seed=seed)
    assert scenario.model.metadata is not None
    train_frame = scenario.split.train
    unique_ids = list(train_frame["request_id"].unique())

    results = {}
    for frac in _FRACTIONS:
        rng = random.Random(seed)
        rng.shuffle(unique_ids)
        keep = set(unique_ids[: max(3, int(len(unique_ids) * frac))])
        subset = train_frame[train_frame["request_id"].isin(keep)]

        model = train_router_model(
            subset,
            scenario.dataset.version,
            random_state=seed,
            n_estimators=scenario.model.metadata.n_estimators,
            max_depth=scenario.model.metadata.max_depth,
        )
        policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
        rows = evaluate_policy(
            policy, scenario.split.test, scenario.dataset.requests, scenario.profiles
        )
        frame = rows_to_frame(rows)
        m = compute_policy_metrics(frame, "neuralroute")
        results[f"{int(frac * 100)}pct"] = {
            "train_requests": len(keep),
            "mean_quality": m.mean_quality,
            "mean_regret": m.mean_regret,
            "mean_oracle_gap": m.mean_oracle_gap,
            "fallback_rate": m.fallback_rate,
            "success_rate": m.success_rate,
        }

    return {"results": results, "dataset_version": scenario.dataset.version}
