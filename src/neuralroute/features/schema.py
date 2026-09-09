"""Versioned feature schema for the routing model.

Every experiment records `FEATURE_VERSION` in its metadata (see
neuralroute.experiments.runner) so a training run can always be traced back
to the exact feature definition that produced it.
"""

from __future__ import annotations

FEATURE_VERSION = "v1"

# Ordered feature names. Order matters: `FeatureExtractor.to_array` and every
# trained model rely on this fixed ordering.
FEATURE_NAMES: tuple[str, ...] = (
    "length_tokens",
    "requested_output_tokens",
    "difficulty",
    "ambiguity",
    "num_instructions",
    "multi_step",
    "requires_structured_output",
    "is_code",
    "is_math",
    "is_reasoning",
    "is_qa",
    "is_structured_output_task",
    "is_creative",
    "is_summarization",
)

CATEGORICAL_TASK_FEATURES: tuple[str, ...] = (
    "is_code",
    "is_math",
    "is_reasoning",
    "is_qa",
    "is_structured_output_task",
    "is_creative",
    "is_summarization",
)


def feature_dim() -> int:
    return len(FEATURE_NAMES)
