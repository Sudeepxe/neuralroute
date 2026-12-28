from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neuralroute.cli.main import app

runner = CliRunner()


@pytest.fixture()
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_doctor_runs(isolated_cwd):
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "python" in result.stdout


def test_init_creates_directories(isolated_cwd):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (isolated_cwd / "evidence").exists()


def test_health_runs_synthetic_pipeline(isolated_cwd):
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    assert "healthy" in result.stdout


def test_dataset_validate_reports_no_leakage(isolated_cwd):
    result = runner.invoke(app, ["dataset", "validate", "--n-requests", "150"])
    assert result.exit_code == 0
    assert "No leakage" in result.stdout


def test_dataset_inspect_runs(isolated_cwd):
    result = runner.invoke(app, ["dataset", "inspect", "--n-requests", "100"])
    assert result.exit_code == 0


def test_train_then_route(isolated_cwd):
    result = runner.invoke(app, ["train", "--n-requests", "300"])
    assert result.exit_code == 0, result.stdout
    result = runner.invoke(app, ["route", "--task-type", "code", "--difficulty", "0.9"])
    assert result.exit_code == 0, result.stdout
    assert "selected=" in result.stdout


def test_benchmark_command_renders_table(isolated_cwd):
    result = runner.invoke(app, ["benchmark", "--seed", "1", "--n-requests", "300"])
    assert result.exit_code == 0, result.stdout
    assert "NeuralRoute Benchmark" in result.stdout
    assert "Evidence written" in result.stdout


def test_experiment_run_ablations(isolated_cwd):
    result = runner.invoke(app, ["experiment", "run", "--scenario", "dataset_size", "--seed", "1"])
    assert result.exit_code == 0, result.stdout
    assert "complete" in result.stdout


def test_unknown_scenario_fails_cleanly(isolated_cwd):
    result = runner.invoke(app, ["experiment", "run", "--scenario", "does_not_exist"])
    assert result.exit_code != 0


EVIDENCE = Path(__file__).parents[2] / "evidence"


@pytest.fixture()
def saved_benchmark(isolated_cwd):
    """A small benchmark, configured by a file, with one setting overridden."""
    (isolated_cwd / "small.yaml").write_text(
        "seed: 3\nn_requests: 200\nmodel: {n_estimators: 10, max_depth: 4}\n"
    )
    result = runner.invoke(app, ["benchmark", "--config", "small.yaml", "--n-requests", "220"])
    assert result.exit_code == 0, result.stdout
    return isolated_cwd / "evidence" / "benchmarks" / "main_benchmark_latest.json"


def test_benchmark_uses_and_records_the_config(saved_benchmark):
    data = json.loads(saved_benchmark.read_text())
    assert data["metadata"]["seed"] == 3
    assert data["metadata"]["config"]["parameters"]["n_requests"] == 220
    assert data["metrics"]["model_metadata"]["n_estimators"] == 10


@pytest.mark.parametrize("text", [None, "sed: 1"])
def test_benchmark_rejects_a_bad_config(isolated_cwd, text):
    if text:
        (isolated_cwd / "bad.yaml").write_text(text)
    result = runner.invoke(app, ["benchmark", "--config", "bad.yaml"])
    assert result.exit_code == 1
    assert "Invalid benchmark settings" in result.stdout
    assert not (isolated_cwd / "evidence").exists()


def test_reproduce_reruns_main_benchmark_and_leaves_evidence_alone(saved_benchmark):
    before = {p: p.read_bytes() for p in saved_benchmark.parent.iterdir()}
    result = runner.invoke(app, ["experiment", "reproduce", "benchmarks", "main_benchmark"])
    assert result.exit_code == 0, result.stdout
    assert "reproduced" in result.stdout
    assert {p: p.read_bytes() for p in saved_benchmark.parent.iterdir()} == before


def test_verify_fails_when_a_published_number_is_wrong(saved_benchmark, tmp_path):
    verify = ["experiment", "verify", "--only", "main_benchmark", "--markdown", "summary.md"]
    assert runner.invoke(app, verify).exit_code == 0

    data = json.loads(saved_benchmark.read_text())
    data["metrics"]["comparison_table"][0]["mean_quality"] += 0.1
    saved_benchmark.write_text(json.dumps(data))
    result = runner.invoke(app, verify)
    assert result.exit_code == 1
    assert "mean_quality" in result.stdout
    summary = (tmp_path / "summary.md").read_text()
    assert "Reproduced" in summary and "**Differs**" in summary


def test_verify_rejects_an_unknown_result(isolated_cwd):
    assert runner.invoke(app, ["experiment", "verify", "--only", "nope"]).exit_code == 1


def test_compare_shows_metrics_of_the_published_runs(monkeypatch):
    monkeypatch.chdir(EVIDENCE.parent)
    monkeypatch.setenv("COLUMNS", "200")
    result = runner.invoke(
        app, ["experiment", "compare", "benchmarks", "benchmark", "main_benchmark"]
    )
    assert result.exit_code == 0, result.stdout
    row = next(
        line for line in result.stdout.splitlines() if "comparison_table/neuralroute/mean_q" in line
    )
    assert row.count("0.7764") == 2


def test_compare_reports_a_missing_artifact(isolated_cwd):
    result = runner.invoke(app, ["experiment", "compare", "benchmarks", "nope"])
    assert result.exit_code == 1
    assert "No such artifact" in result.stdout
