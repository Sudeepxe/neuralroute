from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neuralroute.experiments import reproduction
from neuralroute.experiments.reproduction import (
    PUBLISHED,
    TOLERANCE,
    _saved_benchmark_config,
    compare_metrics,
    flatten_metrics,
)

EVIDENCE = Path(__file__).parents[2] / "evidence"

RESULT = {
    "comparison_table": [
        {"policy_name": "neuralroute", "mean_quality": 0.8, "n_requests": 600},
        {"policy_name": "random", "mean_quality": 0.5, "n_requests": 600},
    ],
    "dataset_version": "abc",
    "model_metadata": {"trained_at": "yesterday"},
}


def test_flatten_names_list_entries_by_meaning():
    flat = flatten_metrics(RESULT)
    assert flat["comparison_table/neuralroute/mean_quality"] == 0.8
    assert not any("trained_at" in path for path in flat)


def test_identical_and_reordered_results_reproduce():
    reordered = copy.deepcopy(RESULT)
    reordered["comparison_table"].reverse()
    comparison = compare_metrics(RESULT, reordered)
    assert comparison.ok
    assert comparison.n_identical == comparison.n_values


def _changed(**changes) -> dict:
    result = copy.deepcopy(RESULT)
    result["comparison_table"][0].update(changes)
    return result


def test_small_differences_pass_and_are_reported():
    comparison = compare_metrics(RESULT, _changed(mean_quality=0.8 + TOLERANCE / 2))
    assert comparison.ok
    assert comparison.largest_path == "comparison_table/neuralroute/mean_quality"


@pytest.mark.parametrize(
    "changes",
    [
        {"mean_quality": 0.8 + 2 * TOLERANCE},
        {"mean_quality": None},
        {"mean_quality": float("nan")},
        {"n_requests": 500},
    ],
)
def test_real_differences_fail(changes):
    assert not compare_metrics(RESULT, _changed(**changes)).ok


def test_missing_extra_and_empty_results_fail():
    missing = copy.deepcopy(RESULT)
    del missing["comparison_table"][1]
    assert not compare_metrics(RESULT, missing).ok
    assert not compare_metrics(missing, RESULT).ok
    assert not compare_metrics({}, {}).ok
    assert not compare_metrics(RESULT, {**RESULT, "dataset_version": "xyz"}).ok


def test_every_published_result_exists_and_can_be_rerun():
    for name, category in PUBLISHED.items():
        metadata = json.loads((EVIDENCE / category / f"{name}_latest.json").read_text())["metadata"]
        assert metadata["experiment_name"] == name
        if name != "main_benchmark":
            assert callable(reproduction.load_scenario(name).run)


def test_v1_main_benchmark_is_rerun_with_what_it_really_used():
    """It recorded configs/main.yaml without reading it."""
    config = _saved_benchmark_config(3, {"n_requests": 900, "config": "gone.yaml"})
    assert (config.seed, config.n_requests) == (3, 900)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="unknown scenario"):
        reproduction.load_scenario("os")
