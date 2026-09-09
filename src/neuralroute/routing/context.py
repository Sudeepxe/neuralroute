"""Everything a routing policy needs besides the request itself."""

from __future__ import annotations

from dataclasses import dataclass, field

from neuralroute.config.routing_config import RoutingConstraints, UtilityWeights
from neuralroute.inference.health import HealthSnapshot
from neuralroute.simulation.model_profiles import ModelProfile


@dataclass(frozen=True)
class RoutingContext:
    candidates: tuple[ModelProfile, ...]
    constraints: RoutingConstraints
    utility_weights: UtilityWeights
    health: dict[str, HealthSnapshot] = field(default_factory=dict)
    confidence_threshold: float = 0.4

    def health_for(self, model_id: str) -> HealthSnapshot | None:
        return self.health.get(model_id)

    def failure_probability_for(self, profile: ModelProfile) -> float:
        snap = self.health_for(profile.model_id)
        if snap is None or snap.window_size < 5:
            return profile.base_failure_prob
        # Blend the static profile prior with observed live error rate so a
        # model that has recently started failing more is penalized even
        # before its circuit breaker opens.
        return 0.5 * profile.base_failure_prob + 0.5 * snap.error_rate
