"""Configuration structures for the routing decision problem.

These are plain, serializable dataclasses (not pydantic-settings) because they
are frequently constructed programmatically inside experiments and hashed for
reproducibility metadata (see `neuralroute.experiments.runner`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class UtilityWeights:
    """Coefficients of the linear utility function used by every routing
    policy that reasons about trade-offs (see `neuralroute.routing.utility`).

    utility = quality - lambda_cost * cost - lambda_latency * latency_s
                       - lambda_failure * failure_probability
    """

    lambda_cost: float = 2.0
    lambda_latency: float = 0.15
    lambda_failure: float = 1.5

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RoutingConstraints:
    """Hard limits for one request.

    The first five decide which models are eligible. `max_retries` and
    `deadline_s` apply once a model is chosen: pass them to
    `ModelClient.execute`, as the API's `/infer` does. Offline experiments
    replay recorded outcomes, so neither affects them.
    """

    max_cost_usd: float | None = None
    max_latency_s: float | None = None
    min_expected_quality: float | None = None
    allowed_models: tuple[str, ...] | None = None
    blocked_models: tuple[str, ...] = field(default_factory=tuple)
    max_retries: int = 2
    deadline_s: float | None = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["allowed_models"] = list(self.allowed_models) if self.allowed_models else None
        d["blocked_models"] = list(self.blocked_models)
        return d


@dataclass(frozen=True)
class RouterPolicyConfig:
    """Full configuration bundle for a routing policy run, used to compute a
    reproducibility hash for experiment metadata."""

    policy_name: str
    utility_weights: UtilityWeights = field(default_factory=UtilityWeights)
    constraints: RoutingConstraints = field(default_factory=RoutingConstraints)
    confidence_threshold: float = 0.4
    feature_version: str = "v1"

    def config_hash(self) -> str:
        payload = {
            "policy_name": self.policy_name,
            "utility_weights": self.utility_weights.as_dict(),
            "constraints": self.constraints.as_dict(),
            "confidence_threshold": self.confidence_threshold,
            "feature_version": self.feature_version,
        }
        blob = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]
