"""Structured, explainable routing decision record."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class CandidateScore:
    """One candidate model as considered during a routing decision — the
    building block that makes a `RoutingDecision` explainable."""

    model_id: str
    eligible: bool
    exclusion_reason: str | None
    predicted_quality: float | None
    estimated_cost_usd: float | None
    estimated_latency_s: float | None
    failure_probability: float | None
    utility: float | None


@dataclass(frozen=True)
class RoutingDecision:
    request_id: str
    policy_name: str
    feature_version: str
    config_hash: str
    selected_model: str | None
    predicted_utility: float | None
    confidence: float | None
    candidates: tuple[CandidateScore, ...]
    fallback_triggered: bool
    fallback_reason: str | None
    constraints_satisfied: bool
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def explain(self) -> str:
        lines = [
            f"request={self.request_id} policy={self.policy_name} "
            f"selected={self.selected_model} confidence={self.confidence}",
        ]
        for c in self.candidates:
            status = "eligible" if c.eligible else f"excluded ({c.exclusion_reason})"
            lines.append(
                f"  - {c.model_id}: {status} quality={c.predicted_quality} "
                f"cost={c.estimated_cost_usd} latency={c.estimated_latency_s} utility={c.utility}"
            )
        if self.fallback_triggered:
            lines.append(f"  fallback triggered: {self.fallback_reason}")
        return "\n".join(lines)
