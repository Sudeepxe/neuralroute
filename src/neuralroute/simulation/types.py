"""Core value types for the deterministic simulation environment.

NeuralRoute is evaluated primarily against a controlled, seeded simulator
rather than paid external APIs (see docs/architecture/simulation.md and
ADR-003). Every quantity produced here comes from executable, documented
logic — no numbers are hand-invented and inserted into reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TaskType(StrEnum):
    QA = "qa"
    CODE = "code"
    MATH = "math"
    REASONING = "reasoning"
    STRUCTURED_OUTPUT = "structured_output"
    CREATIVE = "creative"
    SUMMARIZATION = "summarization"


@dataclass(frozen=True)
class SimulatedRequest:
    """A synthetic request. NeuralRoute never stores real user prompts in the
    simulator — only the structural attributes needed to drive routing."""

    request_id: str
    task_type: TaskType
    difficulty: float  # 0.0 (trivial) .. 1.0 (very hard)
    length_tokens: int
    requires_structured_output: bool
    ambiguity: float  # 0.0 (unambiguous) .. 1.0 (highly ambiguous)
    multi_step: bool
    num_instructions: int
    requested_output_tokens: int
    domain: str


@dataclass(frozen=True)
class Outcome:
    """Result of executing a `SimulatedRequest` against one candidate model."""

    model_id: str
    success: bool
    failure_reason: str | None
    quality: float  # 0.0 .. 1.0, 0.0 when success is False
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timed_out: bool
