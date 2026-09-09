from __future__ import annotations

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
