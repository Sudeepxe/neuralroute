from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from neuralroute.config.benchmark_config import BenchmarkConfig, load_benchmark_config
from neuralroute.experiments.scenarios import benchmark

MAIN = Path(__file__).parents[2] / "configs" / "main.yaml"


def test_main_yaml_states_the_defaults():
    """`benchmark` with and without the file must be the same run."""
    assert load_benchmark_config(MAIN) == BenchmarkConfig()
    assert set(yaml.safe_load(MAIN.read_text())) == set(BenchmarkConfig.model_fields)


def test_overrides_win_over_the_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seed: 7\nn_requests: 500\n")
    config = load_benchmark_config(path, seed=9, n_requests=None)
    assert (config.seed, config.n_requests) == (9, 500)


@pytest.mark.parametrize(
    "text",
    [
        "sed: 7",
        "model: {n_trees: 5}",
        "train_frac: 0.9",
        "confidence_threshold: 2",
        "candidate_models: [local-cheap]",
        "candidate_models: [local-cheap, gpt-9]",
        "- a list",
    ],
)
def test_mistakes_are_rejected(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    with pytest.raises((ValidationError, ValueError)):
        load_benchmark_config(path)


def test_every_setting_reaches_the_benchmark():
    small = {"n_requests": 200, "model": {"n_estimators": 10, "max_depth": 3}}
    base = benchmark.run_config(BenchmarkConfig(**small))
    assert base["model_metadata"]["n_estimators"] == 10
    assert base["model_metadata"]["max_depth"] == 3

    two = benchmark.run_config(
        BenchmarkConfig(**small, candidate_models=("local-cheap", "local-strong"))
    )
    assert two["model_metadata"]["model_ids"] == ["local-cheap", "local-strong"]

    more_test_data = benchmark.run_config(BenchmarkConfig(**small, train_frac=0.5))
    assert more_test_data["n_test_requests"] > base["n_test_requests"]

    def neural(result):
        return next(r for r in result["comparison_table"] if r["policy_name"] == "neuralroute")

    costly = benchmark.run_config(BenchmarkConfig(**small, utility_weights={"lambda_cost": 200.0}))
    assert neural(costly)["mean_cost_usd"] < neural(base)["mean_cost_usd"]

    always_unsure = benchmark.run_config(BenchmarkConfig(**small, confidence_threshold=1.0))
    assert neural(always_unsure)["fallback_rate"] > neural(base)["fallback_rate"]
