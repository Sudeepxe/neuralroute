"""Re-run saved experiments and compare the results with what was published.

Repeated runs on one machine are identical. Between platforms, tiny
floating-point differences can change a few forest splits and so a few routing
decisions, which is why the comparison allows `TOLERANCE` on rates and scores
instead of demanding equality. Nothing here writes to `evidence/`.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from neuralroute.config.benchmark_config import BenchmarkConfig, load_benchmark_config

# Scenario module name -> its directory in evidence/.
SCENARIO_CATEGORY = {
    "benchmark": "benchmarks",
    "ablations": "ablations",
    "dataset_size": "benchmarks",
    "distribution_shift": "drift",
    "degradation": "drift",
    "outage": "failure_cases",
    "price_shift": "cost",
}
# `neuralroute benchmark` saves the benchmark scenario under its own name.
PUBLISHED = {**SCENARIO_CATEGORY, "main_benchmark": "benchmarks"}

# Largest accepted absolute difference in a rate, score, dollar or second.
TOLERANCE = 0.01

# Fields that name an entry of a list, so entries are matched by meaning
# instead of position.
_ENTRY_KEYS = ("policy_name", "metric", "policy_b", "difficulty_bucket")
# Not results: when the model was trained, and a sentence repeating the numbers.
_IGNORED = {"trained_at", "interpretation"}


def load_scenario(name: str) -> ModuleType:
    if name not in SCENARIO_CATEGORY:
        raise ValueError(f"unknown scenario '{name}', choose from {list(SCENARIO_CATEGORY)}")
    return importlib.import_module(f"neuralroute.experiments.scenarios.{name}")


def flatten_metrics(value: Any, path: str = "") -> dict[str, Any]:
    """Turn nested metrics into `{"comparison_table/neuralroute/mean_quality": 0.78}`."""
    if isinstance(value, dict):
        entries = [(str(k), v) for k, v in value.items() if k not in _IGNORED]
    elif isinstance(value, list | tuple):
        entries = []
        for i, item in enumerate(value):
            keys = (
                [str(item[k]) for k in _ENTRY_KEYS if k in item] if isinstance(item, dict) else []
            )
            entries.append((" vs ".join(keys) or str(i), item))
    else:
        return {path: value}
    flat: dict[str, Any] = {}
    for key, item in entries:
        flat.update(flatten_metrics(item, f"{path}/{key}" if path else key))
    return flat


@dataclass
class Comparison:
    n_values: int = 0
    n_identical: int = 0
    largest_difference: float = 0.0
    largest_path: str | None = None
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_values > 0 and not self.failures

    def summary(self) -> str:
        text = f"{self.n_identical} of {self.n_values} values identical"
        if self.largest_path:
            text += f", largest difference {self.largest_difference:.4f} ({self.largest_path})"
        return text


def compare_metrics(
    published: dict[str, Any], rerun_metrics: dict[str, Any], tolerance: float = TOLERANCE
) -> Comparison:
    """Every published value must be present again and within `tolerance`.
    Text, such as the dataset version, and missing values must match exactly."""
    old, new = flatten_metrics(published), flatten_metrics(rerun_metrics)
    result = Comparison(n_values=len(old))
    for path in old.keys() | new.keys():
        if path not in new or path not in old:
            where = "rerun" if path not in new else "published result"
            result.failures.append(f"{path}: missing from the {where}")
            continue
        a, b = old[path], new[path]
        if a == b:
            result.n_identical += 1
            continue
        if not (_is_number(a) and _is_number(b)):
            result.failures.append(f"{path}: published {a!r}, rerun {b!r}")
            continue
        # Counts scale with the number of requests, so compare them relatively.
        difference = abs(a - b) / max(abs(a), 1.0)
        if not difference <= tolerance:
            result.failures.append(f"{path}: published {a:.6g}, rerun {b:.6g}")
        if difference > result.largest_difference:
            result.largest_difference, result.largest_path = difference, path
    result.failures.sort()
    return result


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def rerun(metadata: dict[str, Any]) -> dict[str, Any]:
    """Run the experiment described by a saved result's metadata."""
    name, seed, config = metadata["experiment_name"], metadata["seed"], metadata["config"]
    if name == "main_benchmark":
        from neuralroute.experiments.scenarios.benchmark import run_config

        return run_config(_saved_benchmark_config(seed, config))
    return load_scenario(name).run(seed=seed)


def _saved_benchmark_config(seed: int, config: dict[str, Any]) -> BenchmarkConfig:
    if "parameters" in config:
        return BenchmarkConfig.model_validate(config["parameters"])
    # Results saved up to v1.0.0 name a YAML file that was never read. They
    # used the defaults with the recorded number of requests.
    return load_benchmark_config(seed=seed, n_requests=config["n_requests"])
