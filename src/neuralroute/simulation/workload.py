"""Deterministic synthetic workload generation.

`WorkloadConfig` fully parameterizes a request distribution. Two configs with
different parameters are used to construct the distribution-shift and
difficulty-mix experiments (see neuralroute/experiments/scenarios).
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field

from neuralroute.simulation.types import SimulatedRequest, TaskType

_DOMAINS = ("engineering", "finance", "support", "research", "general", "legal", "marketing")


@dataclass(frozen=True)
class WorkloadConfig:
    """Parameters of a request-distribution scenario. `task_weights` and
    `difficulty_mean`/`difficulty_std` are the two levers scenario
    experiments perturb to create distribution shift."""

    name: str
    task_weights: dict[TaskType, float] = field(default_factory=lambda: {t: 1.0 for t in TaskType})
    difficulty_mean: float = 0.45
    difficulty_std: float = 0.22
    length_mean_tokens: int = 220
    length_std_tokens: int = 140
    structured_output_prob: float = 0.18
    ambiguity_mean: float = 0.25
    ambiguity_std: float = 0.18
    multi_step_prob: float = 0.30


def _weighted_choice(rng: random.Random, weights: dict[TaskType, float]) -> TaskType:
    tasks = list(weights.keys())
    probs = list(weights.values())
    total = sum(probs)
    probs = [p / total for p in probs]
    return rng.choices(tasks, weights=probs, k=1)[0]


def generate_requests(config: WorkloadConfig, n: int, seed: int) -> list[SimulatedRequest]:
    """Generate `n` synthetic requests deterministically from `seed`."""

    rng = random.Random(seed)
    requests: list[SimulatedRequest] = []
    for _i in range(n):
        task_type = _weighted_choice(rng, config.task_weights)
        difficulty = min(1.0, max(0.0, rng.gauss(config.difficulty_mean, config.difficulty_std)))
        length = max(8, int(rng.gauss(config.length_mean_tokens, config.length_std_tokens)))
        ambiguity = min(1.0, max(0.0, rng.gauss(config.ambiguity_mean, config.ambiguity_std)))
        multi_step = rng.random() < config.multi_step_prob
        structured = rng.random() < config.structured_output_prob
        num_instructions = 1 + int(abs(rng.gauss(1.5, 1.2)))
        requested_output = max(16, int(rng.gauss(180, 120)))
        domain = rng.choice(_DOMAINS)

        requests.append(
            SimulatedRequest(
                request_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                task_type=task_type,
                difficulty=difficulty,
                length_tokens=length,
                requires_structured_output=structured,
                ambiguity=ambiguity,
                multi_step=multi_step,
                num_instructions=num_instructions,
                requested_output_tokens=requested_output,
                domain=domain,
            )
        )
    return requests


def default_workload() -> WorkloadConfig:
    return WorkloadConfig(name="default")
