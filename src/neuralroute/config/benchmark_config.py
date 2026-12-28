"""Benchmark parameters, loaded from a YAML file such as `configs/main.yaml`.

Unknown keys and out-of-range values are errors: a misspelled setting that is
silently ignored would make a result look like something it is not.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neuralroute.config.routing_config import UtilityWeights
from neuralroute.simulation.model_profiles import ModelProfile, default_profiles


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ForestConfig(_Section):
    n_estimators: int = Field(200, ge=1)
    max_depth: int | None = Field(8, ge=1)


class UtilityWeightsConfig(_Section):
    lambda_cost: float = Field(UtilityWeights.lambda_cost, ge=0)
    lambda_latency: float = Field(UtilityWeights.lambda_latency, ge=0)
    lambda_failure: float = Field(UtilityWeights.lambda_failure, ge=0)

    def to_weights(self) -> UtilityWeights:
        return UtilityWeights(**self.model_dump())


class BenchmarkConfig(_Section):
    seed: int = 42
    n_requests: int = Field(4000, ge=1)
    train_frac: float = Field(0.70, gt=0, lt=1)
    val_frac: float = Field(0.15, gt=0, lt=1)
    model: ForestConfig = ForestConfig()
    utility_weights: UtilityWeightsConfig = UtilityWeightsConfig()
    confidence_threshold: float = Field(0.4, ge=0, le=1)
    candidate_models: tuple[str, ...] = tuple(default_profiles())

    @field_validator("candidate_models")
    @classmethod
    def _known_models(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        known = default_profiles()
        unknown = [m for m in value if m not in known]
        if unknown:
            raise ValueError(f"unknown models {unknown}, choose from {list(known)}")
        if len(set(value)) != len(value) or len(value) < 2:
            raise ValueError("list at least two different models")
        return value

    @model_validator(mode="after")
    def _leaves_a_test_split(self) -> BenchmarkConfig:
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must be below 1 to leave a test split")
        return self

    def profiles(self) -> dict[str, ModelProfile]:
        return {k: p for k, p in default_profiles().items() if k in self.candidate_models}


def load_benchmark_config(path: str | Path | None = None, **overrides: Any) -> BenchmarkConfig:
    """Read `path`, then apply every override that is not None. Without a path
    the defaults are used, which match `configs/main.yaml`."""
    data: Any = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a mapping of settings")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return BenchmarkConfig.model_validate(data)
