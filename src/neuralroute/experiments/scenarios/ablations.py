"""Feature and mechanism ablation studies (section 23).

Each ablation retrains NeuralRoute's quality model with a named feature
group zeroed out at both train and inference time, then evaluates it on the
same held-out test split used by the main benchmark. `no_confidence_gate`
instead disables the confidence-based fallback mechanism (threshold=0)
rather than a feature group.

Honesty note: cost and latency are *not* learned features in this
architecture — they are computed deterministically from the candidate
profile and request length (see neuralroute.simulation.outcome). "No cost
features" / "no latency features" ablations from the original design brief
are therefore not applicable to NeuralRoute's current design and are
reported as such rather than faked; see docs/research/report.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.experiments.scenarios.common import TrainedScenario, build_and_train
from neuralroute.features.extractor import AblationFeatureExtractor, FeatureExtractor
from neuralroute.features.schema import FEATURE_NAMES
from neuralroute.models.router_model import RouterModel
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.training.train import train_router_model

_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "no_difficulty_ambiguity": ("difficulty", "ambiguity"),
    "no_length_features": (
        "length_tokens",
        "requested_output_tokens",
        "num_instructions",
        "multi_step",
    ),
    "no_task_type_features": tuple(f for f in FEATURE_NAMES if f.startswith("is_")),
    "no_structured_output_flag": ("requires_structured_output",),
}


def _zero_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    frame = frame.copy()
    for c in columns:
        frame[c] = 0.0
    return frame


def _train_with_zeroed_features(
    scenario: TrainedScenario, seed: int, zeroed: tuple[str, ...]
) -> RouterModel:
    train_zeroed = _zero_columns(scenario.split.train, zeroed)
    assert scenario.model.metadata is not None
    return train_router_model(
        train_zeroed,
        scenario.dataset.version,
        random_state=seed,
        n_estimators=scenario.model.metadata.n_estimators,
        max_depth=scenario.model.metadata.max_depth,
    )


@dataclass
class AblationResult:
    name: str
    mean_quality: float
    mean_regret: float
    mean_oracle_gap: float
    fallback_rate: float
    quality_delta_vs_full: float


def run(seed: int = 42, n_requests: int = 4000) -> dict:
    scenario = build_and_train(n_requests=n_requests, seed=seed)

    def eval_model(
        model: RouterModel, extractor: FeatureExtractor, threshold: float = 0.4
    ) -> pd.DataFrame:
        policy = NeuralRoutePolicy(
            model,
            RouterPolicyConfig(policy_name="neuralroute", confidence_threshold=threshold),
            extractor=extractor,
        )
        rows = evaluate_policy(
            policy, scenario.split.test, scenario.dataset.requests, scenario.profiles
        )
        return rows_to_frame(rows)

    results: dict[str, AblationResult] = {}

    full_frame = eval_model(scenario.model, FeatureExtractor())
    full_metrics = compute_policy_metrics(full_frame, "neuralroute")
    results["full_features"] = AblationResult(
        name="full_features",
        mean_quality=full_metrics.mean_quality,
        mean_regret=full_metrics.mean_regret,
        mean_oracle_gap=full_metrics.mean_oracle_gap,
        fallback_rate=full_metrics.fallback_rate,
        quality_delta_vs_full=0.0,
    )

    for name, group in _FEATURE_GROUPS.items():
        ablated_model = _train_with_zeroed_features(scenario, seed, group)
        frame = eval_model(ablated_model, AblationFeatureExtractor(group))
        m = compute_policy_metrics(frame, "neuralroute")
        results[name] = AblationResult(
            name=name,
            mean_quality=m.mean_quality,
            mean_regret=m.mean_regret,
            mean_oracle_gap=m.mean_oracle_gap,
            fallback_rate=m.fallback_rate,
            quality_delta_vs_full=m.mean_quality - full_metrics.mean_quality,
        )

    no_confidence_frame = eval_model(scenario.model, FeatureExtractor(), threshold=0.0)
    m = compute_policy_metrics(no_confidence_frame, "neuralroute")
    results["no_confidence_gate"] = AblationResult(
        name="no_confidence_gate",
        mean_quality=m.mean_quality,
        mean_regret=m.mean_regret,
        mean_oracle_gap=m.mean_oracle_gap,
        fallback_rate=m.fallback_rate,
        quality_delta_vs_full=m.mean_quality - full_metrics.mean_quality,
    )

    return {
        "not_applicable": [
            "no_cost_features",
            "no_latency_features (cost/latency are not learned inputs)",
        ],
        "results": {k: v.__dict__ for k, v in results.items()},
        "dataset_version": scenario.dataset.version,
    }
