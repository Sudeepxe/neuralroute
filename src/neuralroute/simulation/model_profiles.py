"""Candidate model profiles for the deterministic simulator.

Each profile is *executable configuration*: the numbers below parameterize
the `OutcomeSimulator`, they are not fabricated benchmark results. Three
illustrative tiers are provided. Names are internal simulation identifiers,
not real provider/model names.
"""

from __future__ import annotations

from dataclasses import dataclass

from neuralroute.simulation.types import TaskType


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    tier: str

    # Quality: mean quality in [0, 1] per task type when difficulty == 0.
    base_quality_by_task: dict[TaskType, float]
    # How much quality degrades as difficulty -> 1.0 (higher = degrades more).
    difficulty_sensitivity: float
    quality_noise_std: float

    # Latency: latency_s = latency_base_s + latency_per_token_s * total_tokens + jitter
    latency_base_s: float
    latency_per_token_s: float
    latency_jitter_std: float

    # Cost, USD per 1000 tokens.
    cost_per_1k_input: float
    cost_per_1k_output: float

    # Reliability.
    base_failure_prob: float
    timeout_prob: float
    max_concurrency: int

    def quality_for(self, task_type: TaskType) -> float:
        return self.base_quality_by_task.get(task_type, 0.5)


def default_profiles() -> dict[str, ModelProfile]:
    """The three baseline candidate models used throughout NeuralRoute's
    experiments. See docs/adr/ADR-003-simulator-design.md for rationale."""

    cheap = ModelProfile(
        model_id="local-cheap",
        tier="cheap",
        base_quality_by_task={
            TaskType.QA: 0.72,
            TaskType.CODE: 0.55,
            TaskType.MATH: 0.50,
            TaskType.REASONING: 0.48,
            TaskType.STRUCTURED_OUTPUT: 0.68,
            TaskType.CREATIVE: 0.70,
            TaskType.SUMMARIZATION: 0.75,
        },
        difficulty_sensitivity=0.55,
        quality_noise_std=0.06,
        latency_base_s=0.12,
        latency_per_token_s=0.00028,
        latency_jitter_std=0.03,
        cost_per_1k_input=0.00015,
        cost_per_1k_output=0.0006,
        base_failure_prob=0.015,
        timeout_prob=0.01,
        max_concurrency=64,
    )

    balanced = ModelProfile(
        model_id="local-balanced",
        tier="balanced",
        base_quality_by_task={
            TaskType.QA: 0.84,
            TaskType.CODE: 0.78,
            TaskType.MATH: 0.75,
            TaskType.REASONING: 0.76,
            TaskType.STRUCTURED_OUTPUT: 0.85,
            TaskType.CREATIVE: 0.82,
            TaskType.SUMMARIZATION: 0.86,
        },
        difficulty_sensitivity=0.35,
        quality_noise_std=0.05,
        latency_base_s=0.35,
        latency_per_token_s=0.00060,
        latency_jitter_std=0.06,
        cost_per_1k_input=0.0025,
        cost_per_1k_output=0.010,
        base_failure_prob=0.010,
        timeout_prob=0.008,
        max_concurrency=32,
    )

    strong = ModelProfile(
        model_id="local-strong",
        tier="strong",
        base_quality_by_task={
            TaskType.QA: 0.92,
            TaskType.CODE: 0.91,
            TaskType.MATH: 0.90,
            TaskType.REASONING: 0.93,
            TaskType.STRUCTURED_OUTPUT: 0.90,
            TaskType.CREATIVE: 0.88,
            TaskType.SUMMARIZATION: 0.90,
        },
        difficulty_sensitivity=0.18,
        quality_noise_std=0.04,
        latency_base_s=0.9,
        latency_per_token_s=0.0014,
        latency_jitter_std=0.15,
        cost_per_1k_input=0.015,
        cost_per_1k_output=0.060,
        base_failure_prob=0.006,
        timeout_prob=0.006,
        max_concurrency=12,
    )

    return {p.model_id: p for p in (cheap, balanced, strong)}
