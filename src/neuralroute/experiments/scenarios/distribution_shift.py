"""Distribution-shift experiment (section 25): train under workload A, then
evaluate under A itself plus mild/moderate/severe shifted workloads,
comparing NeuralRoute against the static-rule baseline to see whether (and
how much) each degrades.
"""

from __future__ import annotations

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
from neuralroute.evaluation.metrics import compute_policy_metrics
from neuralroute.experiments.scenarios.common import build_and_train
from neuralroute.routing.baselines import StaticRuleRouter
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.types import TaskType
from neuralroute.simulation.workload import WorkloadConfig
from neuralroute.training.dataset import build_dataset

_TRAIN_WORKLOAD = WorkloadConfig(
    name="train_default",
    task_weights={t: 1.0 for t in TaskType},
    difficulty_mean=0.40,
    difficulty_std=0.20,
)

_SHIFT_WORKLOADS = {
    "no_shift": _TRAIN_WORKLOAD,
    "mild_shift": WorkloadConfig(
        name="mild_shift",
        task_weights={**{t: 1.0 for t in TaskType}, TaskType.CODE: 2.0, TaskType.MATH: 1.8},
        difficulty_mean=0.50,
        difficulty_std=0.20,
    ),
    "moderate_shift": WorkloadConfig(
        name="moderate_shift",
        task_weights={
            **{t: 0.6 for t in TaskType},
            TaskType.CODE: 3.0,
            TaskType.MATH: 2.5,
            TaskType.REASONING: 2.0,
        },
        difficulty_mean=0.60,
        difficulty_std=0.20,
        ambiguity_mean=0.40,
    ),
    "severe_shift": WorkloadConfig(
        name="severe_shift",
        task_weights={
            **{t: 0.2 for t in TaskType},
            TaskType.CODE: 4.0,
            TaskType.MATH: 4.0,
            TaskType.REASONING: 3.0,
        },
        difficulty_mean=0.75,
        difficulty_std=0.18,
        ambiguity_mean=0.55,
        multi_step_prob=0.55,
    ),
}


def run(seed: int = 42, n_requests: int = 3000, eval_requests: int = 1200) -> dict:
    scenario = build_and_train(workload=_TRAIN_WORKLOAD, n_requests=n_requests, seed=seed)

    results = {}
    for shift_name, workload in _SHIFT_WORKLOADS.items():
        eval_dataset = build_dataset(
            workload, eval_requests, seed=seed + 9000, profiles=scenario.profiles
        )

        neural_policy = NeuralRoutePolicy(
            scenario.model, RouterPolicyConfig(policy_name="neuralroute")
        )
        static_policy = StaticRuleRouter()

        shift_results = {}
        for policy in (neural_policy, static_policy):
            rows = evaluate_policy(
                policy, eval_dataset.frame, eval_dataset.requests, scenario.profiles
            )
            frame = rows_to_frame(rows)
            m = compute_policy_metrics(frame, policy.name)
            shift_results[policy.name] = {
                "mean_quality": m.mean_quality,
                "mean_regret": m.mean_regret,
                "mean_oracle_gap": m.mean_oracle_gap,
                "fallback_rate": m.fallback_rate,
                "success_rate": m.success_rate,
            }
        results[shift_name] = shift_results

    return {"results": results, "train_dataset_version": scenario.dataset.version}
