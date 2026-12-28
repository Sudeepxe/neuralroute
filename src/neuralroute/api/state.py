"""Shared application state for the FastAPI service.

Holds the loaded router model, candidate model clients, health registry, and
an in-memory decision log (bounded, request-scoped — not a durable store;
see docs/architecture for the persistence boundary this repo intentionally
leaves out of scope for v1).
"""

from __future__ import annotations

import uuid
from collections import OrderedDict

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.inference.client import ModelClient, RetryPolicy
from neuralroute.inference.health import HealthRegistry
from neuralroute.models.router_model import RouterModel
from neuralroute.providers.simulated import SimulatedProvider
from neuralroute.routing.decision import RoutingDecision
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.model_profiles import default_profiles

_MAX_DECISION_LOG = 5000


class AppState:
    def __init__(self, model: RouterModel, seed: int = 42, health_max_age_s: float | None = 300.0):
        self.profiles = default_profiles()
        self.health_registry = HealthRegistry(max_age_s=health_max_age_s)
        self.model = model
        self.policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
        self.clients: dict[str, ModelClient] = {
            model_id: ModelClient(
                SimulatedProvider(profile, seed=seed + i, real_sleep=True),
                self.health_registry,
                RetryPolicy(),
            )
            for i, (model_id, profile) in enumerate(self.profiles.items())
        }
        self._decisions: OrderedDict[str, RoutingDecision] = OrderedDict()

    def record_decision(self, decision: RoutingDecision) -> None:
        self._decisions[decision.request_id] = decision
        while len(self._decisions) > _MAX_DECISION_LOG:
            self._decisions.popitem(last=False)

    def get_decision(self, request_id: str) -> RoutingDecision | None:
        return self._decisions.get(request_id)

    @staticmethod
    def new_request_id() -> str:
        return str(uuid.uuid4())
