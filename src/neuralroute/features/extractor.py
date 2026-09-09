"""Deterministic feature extraction from a `SimulatedRequest`.

In a deployment against real traffic, this module is the seam where NLP-based
signal (token length, entity counts, heuristic task classifiers, etc.) would
be computed from raw text. Because NeuralRoute's requests are already
structured (`SimulatedRequest`), extraction here is a direct, deterministic
mapping — no model calls, fully unit-testable, versioned via
`neuralroute.features.schema.FEATURE_VERSION`.
"""

from __future__ import annotations

import numpy as np

from neuralroute.features.schema import FEATURE_NAMES, FEATURE_VERSION
from neuralroute.simulation.types import SimulatedRequest, TaskType

_TASK_FEATURE_MAP = {
    TaskType.CODE: "is_code",
    TaskType.MATH: "is_math",
    TaskType.REASONING: "is_reasoning",
    TaskType.QA: "is_qa",
    TaskType.STRUCTURED_OUTPUT: "is_structured_output_task",
    TaskType.CREATIVE: "is_creative",
    TaskType.SUMMARIZATION: "is_summarization",
}


class FeatureExtractor:
    """Maps a `SimulatedRequest` to a named, versioned feature dict/array."""

    version: str = FEATURE_VERSION

    def extract(self, request: SimulatedRequest) -> dict[str, float]:
        features = dict.fromkeys(FEATURE_NAMES, 0.0)
        features["length_tokens"] = float(request.length_tokens)
        features["requested_output_tokens"] = float(request.requested_output_tokens)
        features["difficulty"] = float(request.difficulty)
        features["ambiguity"] = float(request.ambiguity)
        features["num_instructions"] = float(request.num_instructions)
        features["multi_step"] = float(request.multi_step)
        features["requires_structured_output"] = float(request.requires_structured_output)
        task_feature = _TASK_FEATURE_MAP[request.task_type]
        features[task_feature] = 1.0
        return features

    def to_array(self, request: SimulatedRequest) -> np.ndarray:
        features = self.extract(request)
        return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)

    def batch_to_array(self, requests: list[SimulatedRequest]) -> np.ndarray:
        return (
            np.vstack([self.to_array(r) for r in requests])
            if requests
            else np.empty((0, len(FEATURE_NAMES)))
        )


class AblationFeatureExtractor(FeatureExtractor):
    """Zeroes a named subset of features at both train and inference time,
    used by `neuralroute.experiments.scenarios.ablations` to measure each
    feature group's contribution to routing quality."""

    def __init__(self, zeroed_features: tuple[str, ...]):
        self._zeroed_indices = [FEATURE_NAMES.index(f) for f in zeroed_features]
        self.version = f"{FEATURE_VERSION}-ablate({','.join(sorted(zeroed_features))})"

    def to_array(self, request: SimulatedRequest) -> np.ndarray:
        arr = super().to_array(request)
        arr[self._zeroed_indices] = 0.0
        return arr
