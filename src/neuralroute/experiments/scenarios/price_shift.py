"""Price-shift experiment (section 27).

Changes a candidate model's cost parameters and re-evaluates routing without
retraining the quality model (cost/latency are not learned inputs in this
architecture — see ablations.py — so only the utility-weighting side of
routing should react to a price change; the quality predictions are
unaffected, which is itself the point being tested).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from neuralroute.config.routing_config import RouterPolicyConfig, RoutingConstraints
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.experiments.scenarios.common import build_and_train
from neuralroute.routing.baselines import StaticRuleRouter
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.outcome import expected_cost_latency

_SCENARIOS = {
    "baseline_prices": {},
    "cheap_model_price_hike": {"local-cheap": 8.0},
    "strong_model_discount": {"local-strong": 0.15},
}


def _reprice_profiles(profiles, multipliers):
    new_profiles = dict(profiles)
    for model_id, mult in multipliers.items():
        p = profiles[model_id]
        new_profiles[model_id] = replace(
            p,
            cost_per_1k_input=p.cost_per_1k_input * mult,
            cost_per_1k_output=p.cost_per_1k_output * mult,
        )
    return new_profiles


def _recost_frame(frame: pd.DataFrame, requests: dict, new_profiles: dict) -> pd.DataFrame:
    frame = frame.copy()
    new_costs = []
    for row in frame.itertuples():
        req = requests[row.request_id]
        cost, _latency = expected_cost_latency(new_profiles[row.model_id], req)
        new_costs.append(cost)
    frame["cost_usd"] = new_costs
    return frame


def run(seed: int = 42, n_requests: int = 3000) -> dict:
    scenario = build_and_train(n_requests=n_requests, seed=seed)
    results = {}

    for scenario_name, multipliers in _SCENARIOS.items():
        new_profiles = _reprice_profiles(scenario.profiles, multipliers)
        eval_frame = _recost_frame(scenario.split.test, scenario.dataset.requests, new_profiles)

        scenario_results = {}
        for policy in (
            NeuralRoutePolicy(scenario.model, RouterPolicyConfig(policy_name="neuralroute")),
            NeuralRoutePolicy(
                scenario.model,
                RouterPolicyConfig(
                    policy_name="neuralroute_cost_constrained",
                    constraints=RoutingConstraints(max_cost_usd=0.0025),
                ),
            ),
            StaticRuleRouter(),
        ):
            policy_constraints = (
                policy._config.constraints if hasattr(policy, "_config") else RoutingConstraints()
            )
            rows = evaluate_policy(
                policy,
                eval_frame,
                scenario.dataset.requests,
                new_profiles,
                constraints=policy_constraints,
            )
            frame = rows_to_frame(rows)
            m = compute_policy_metrics(frame, policy.name)
            model_share = frame["selected_model"].value_counts(normalize=True).to_dict()
            scenario_results[policy.name] = {
                "mean_quality": m.mean_quality,
                "mean_cost_usd": m.mean_cost_usd,
                "mean_regret": m.mean_regret,
                "model_share": model_share,
            }
        results[scenario_name] = scenario_results

    return {"results": results, "dataset_version": scenario.dataset.version}
