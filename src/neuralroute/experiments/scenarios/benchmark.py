"""Main benchmark matrix (sections 49/50): every baseline plus NeuralRoute,
evaluated on the same held-out test split, with bootstrap CIs and paired
statistical comparisons against NeuralRoute for the primary metrics.
"""

from __future__ import annotations

from neuralroute.config.benchmark_config import BenchmarkConfig
from neuralroute.evaluation.metrics import compute_all_policy_metrics, metrics_by_difficulty_bucket
from neuralroute.evaluation.statistics import paired_comparison
from neuralroute.experiments.scenarios.common import build_and_train, evaluate_all_policies

# cost_usd and regret are lower-is-better; quality is higher-is-better. This
# mapping drives `interpretation(higher_is_better=...)` below — getting it
# backwards would silently mislabel which policy a comparison favors.
_COMPARISON_METRICS: dict[str, bool] = {"quality": True, "cost_usd": False, "regret": False}


def run(seed: int = 42, n_requests: int = 4000) -> dict:
    return run_config(BenchmarkConfig(seed=seed, n_requests=n_requests))


def run_config(config: BenchmarkConfig) -> dict:
    scenario = build_and_train(
        n_requests=config.n_requests,
        seed=config.seed,
        profiles=config.profiles(),
        n_estimators=config.model.n_estimators,
        max_depth=config.model.max_depth,
        train_frac=config.train_frac,
        val_frac=config.val_frac,
    )
    assert scenario.model.metadata is not None
    frame = evaluate_all_policies(
        scenario,
        utility_weights=config.utility_weights.to_weights(),
        confidence_threshold=config.confidence_threshold,
    )

    all_metrics = compute_all_policy_metrics(frame)
    comparison_table = [m.to_dict() for m in all_metrics]

    other_policies = [
        p for p in frame["policy_name"].unique() if p not in ("neuralroute", "oracle")
    ]
    statistical_comparisons = []
    for metric, higher_is_better in _COMPARISON_METRICS.items():
        for other in sorted(other_policies):
            pc = paired_comparison(frame, metric, "neuralroute", other)
            statistical_comparisons.append(
                {
                    "metric": pc.metric,
                    "policy_a": pc.policy_a,
                    "policy_b": pc.policy_b,
                    "mean_diff": pc.mean_diff,
                    "ci_low": pc.ci_low,
                    "ci_high": pc.ci_high,
                    "p_value": pc.p_value,
                    "effect_size_r": pc.effect_size_r,
                    "n_pairs": pc.n_pairs,
                    "higher_is_better": higher_is_better,
                    "interpretation": pc.interpretation(higher_is_better=higher_is_better),
                }
            )

    difficulty_breakdown = {
        policy: metrics_by_difficulty_bucket(frame, policy).to_dict(orient="records")
        for policy in frame["policy_name"].unique()
    }

    return {
        "comparison_table": comparison_table,
        "statistical_comparisons": statistical_comparisons,
        "difficulty_breakdown": difficulty_breakdown,
        "dataset_version": scenario.dataset.version,
        "model_metadata": scenario.model.metadata.to_dict(),
        "n_test_requests": int(len(scenario.split.test["request_id"].unique())),
    }
