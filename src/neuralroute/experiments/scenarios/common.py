"""Shared plumbing for scenario experiments: build a dataset, train
NeuralRoute, and evaluate the full baseline matrix over the same test split.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from neuralroute.config.routing_config import RouterPolicyConfig, RoutingConstraints, UtilityWeights
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.models.router_model import RouterModel
from neuralroute.routing.baselines import (
    CheapestRouter,
    FastestRouter,
    OracleRouter,
    RandomRouter,
    StaticRuleRouter,
)
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.routing.policy import RoutingPolicy
from neuralroute.simulation.model_profiles import ModelProfile, default_profiles
from neuralroute.simulation.workload import WorkloadConfig, default_workload
from neuralroute.training.dataset import RoutingDataset, build_dataset
from neuralroute.training.split import DatasetSplit, split_dataset
from neuralroute.training.train import train_router_model


@dataclass
class TrainedScenario:
    dataset: RoutingDataset
    split: DatasetSplit
    model: RouterModel
    profiles: dict[str, ModelProfile]


def build_and_train(
    *,
    workload: WorkloadConfig | None = None,
    n_requests: int = 3000,
    seed: int = 42,
    profiles: dict[str, ModelProfile] | None = None,
    n_estimators: int = 200,
    max_depth: int | None = 8,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    **outcome_kwargs,
) -> TrainedScenario:
    workload = workload or default_workload()
    profiles = profiles or default_profiles()
    dataset = build_dataset(workload, n_requests, seed, profiles, **outcome_kwargs)
    split = split_dataset(dataset.frame, train_frac=train_frac, val_frac=val_frac, seed=seed)
    model = train_router_model(
        split.train,
        dataset.version,
        random_state=seed,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )
    return TrainedScenario(dataset=dataset, split=split, model=model, profiles=profiles)


def baseline_policies(seed: int = 1) -> list[RoutingPolicy]:
    return [
        RandomRouter(seed=seed),
        CheapestRouter(),
        FastestRouter(),
        StaticRuleRouter(),
    ]


def oracle_ground_truth(
    test_frame: pd.DataFrame,
) -> dict[tuple[str, str], tuple[float, float, float, bool]]:
    return {
        (r.request_id, r.model_id): (r.quality, r.cost_usd, r.latency_s, r.success)
        for r in test_frame.itertuples()
    }


def evaluate_all_policies(
    scenario: TrainedScenario,
    *,
    eval_frame: pd.DataFrame | None = None,
    constraints: RoutingConstraints | None = None,
    utility_weights: UtilityWeights | None = None,
    confidence_threshold: float = 0.4,
    include_oracle: bool = True,
    extra_policies: list[RoutingPolicy] | None = None,
) -> pd.DataFrame:
    eval_frame = eval_frame if eval_frame is not None else scenario.split.test
    constraints = constraints or RoutingConstraints()
    utility_weights = utility_weights or UtilityWeights()

    policies: list[RoutingPolicy] = list(baseline_policies())
    policies.append(
        NeuralRoutePolicy(
            scenario.model,
            RouterPolicyConfig(
                policy_name="neuralroute",
                utility_weights=utility_weights,
                constraints=constraints,
                confidence_threshold=confidence_threshold,
                feature_version=scenario.dataset.version,
            ),
        )
    )
    if extra_policies:
        policies.extend(extra_policies)
    if include_oracle:
        policies.append(OracleRouter(oracle_ground_truth(eval_frame)))

    all_rows = []
    for policy in policies:
        rows = evaluate_policy(
            policy,
            eval_frame,
            scenario.dataset.requests,
            scenario.profiles,
            constraints=constraints,
            utility_weights=utility_weights,
        )
        all_rows.extend(rows)
    return rows_to_frame(all_rows)
