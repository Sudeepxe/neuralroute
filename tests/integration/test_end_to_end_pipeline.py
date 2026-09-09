"""Integration tests: dataset -> split -> train -> evaluate -> statistics,
exercised as a whole rather than unit-by-unit.
"""

from __future__ import annotations

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.evaluation.statistics import bootstrap_ci, paired_comparison
from neuralroute.routing.baselines import OracleRouter, RandomRouter, StaticRuleRouter
from neuralroute.routing.neural_policy import NeuralRoutePolicy


def test_no_train_test_leakage(small_split):
    train_ids = set(small_split.train["request_id"])
    test_ids = set(small_split.validation["request_id"]) | set(small_split.test["request_id"])
    assert train_ids.isdisjoint(test_ids)


def test_neuralroute_beats_random_baseline_on_mean_quality(
    small_model, small_split, small_dataset, profiles
):
    neural = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    random_policy = RandomRouter(seed=3)

    rows = []
    for policy in (neural, random_policy):
        rows.extend(evaluate_policy(policy, small_split.test, small_dataset.requests, profiles))
    frame = rows_to_frame(rows)

    neural_metrics = compute_policy_metrics(frame, "neuralroute")
    random_metrics = compute_policy_metrics(frame, "random")
    assert neural_metrics.mean_quality > random_metrics.mean_quality


def test_oracle_has_zero_regret_by_construction(small_split, small_dataset, profiles):
    gt = {
        (r.request_id, r.model_id): (r.quality, r.cost_usd, r.latency_s, r.success)
        for r in small_split.test.itertuples()
    }
    oracle = OracleRouter(gt)
    rows = evaluate_policy(oracle, small_split.test, small_dataset.requests, profiles)
    frame = rows_to_frame(rows)
    assert (frame["regret"] == 0).all()


def test_bootstrap_ci_contains_point_estimate():
    import numpy as np

    values = np.array([0.1, 0.5, 0.3, 0.9, 0.2, 0.6, 0.4])
    ci = bootstrap_ci(values, "test_metric", n_resamples=500)
    assert ci.ci_low <= ci.point_estimate <= ci.ci_high


def test_paired_comparison_is_symmetric_in_sign(small_model, small_split, small_dataset, profiles):
    neural = NeuralRoutePolicy(small_model, RouterPolicyConfig(policy_name="neuralroute"))
    static = StaticRuleRouter()
    rows = []
    for policy in (neural, static):
        rows.extend(evaluate_policy(policy, small_split.test, small_dataset.requests, profiles))
    frame = rows_to_frame(rows)

    ab = paired_comparison(frame, "quality", "neuralroute", "static_rule")
    ba = paired_comparison(frame, "quality", "static_rule", "neuralroute")
    assert abs(ab.mean_diff + ba.mean_diff) < 1e-9
    assert ab.n_pairs == ba.n_pairs
