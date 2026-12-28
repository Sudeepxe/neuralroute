"""NeuralRoute CLI (Typer)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from neuralroute.config.settings import get_settings
from neuralroute.experiments.reproduction import (
    PUBLISHED,
    SCENARIO_CATEGORY,
    Comparison,
    compare_metrics,
    flatten_metrics,
    load_scenario,
    rerun,
)
from neuralroute.experiments.runner import ExperimentEngine
from neuralroute.simulation.model_profiles import default_profiles
from neuralroute.simulation.workload import default_workload

app = typer.Typer(help="NeuralRoute: learning-based multi-model inference routing.")
dataset_app = typer.Typer(help="Dataset operations.")
experiment_app = typer.Typer(help="Experiment engine operations.")
model_app = typer.Typer(help="Trained model operations.")
report_app = typer.Typer(help="Report generation.")
app.add_typer(dataset_app, name="dataset")
app.add_typer(experiment_app, name="experiment")
app.add_typer(model_app, name="model")
app.add_typer(report_app, name="report")

console = Console()


def _read_artifact(category: str, name: str) -> tuple[Path, dict]:
    """Load a saved result by scenario name (its latest run) or by file name."""
    folder = Path("evidence") / category
    candidates = [folder / f"{name}_latest.json", folder / f"{name.removesuffix('.json')}.json"]
    for path in candidates:
        if path.exists():
            return path, json.loads(path.read_text())
    console.print(f"[red]No such artifact: {candidates[0]}[/red]")
    raise typer.Exit(1)


@app.command()
def init() -> None:
    """Verify/create local directories NeuralRoute expects (datasets, evidence, experiments)."""
    settings = get_settings()
    for d in (settings.datasets_dir, settings.evidence_dir, settings.experiments_dir):
        Path(d).mkdir(parents=True, exist_ok=True)
    console.print("[green]NeuralRoute directories ready.[/green]")


@app.command()
def doctor() -> None:
    """Check that the environment is correctly configured."""
    import importlib.metadata as im

    ok = True
    console.print("[bold]NeuralRoute doctor[/bold]")
    console.print(f"  python: {sys.version.split()[0]}")
    for pkg in ("scikit-learn", "pandas", "numpy", "fastapi", "typer"):
        try:
            console.print(f"  {pkg}: {im.version(pkg)}")
        except im.PackageNotFoundError:
            console.print(f"  [red]{pkg}: MISSING[/red]")
            ok = False
    for d in ("evidence", "datasets", "experiments"):
        console.print(
            f"  dir {d}: {'ok' if Path(d).exists() else 'missing (run `neuralroute init`)'}"
        )
    if not ok:
        raise typer.Exit(1)
    console.print("[green]OK[/green]")


@app.command()
def health() -> None:
    """Quick synthetic pipeline health check (build a tiny dataset, train, evaluate one policy)."""
    from neuralroute.config.routing_config import RouterPolicyConfig
    from neuralroute.evaluation.harness import evaluate_policy
    from neuralroute.routing.neural_policy import NeuralRoutePolicy
    from neuralroute.training.dataset import build_dataset
    from neuralroute.training.split import split_dataset
    from neuralroute.training.train import train_router_model

    profiles = default_profiles()
    ds = build_dataset(default_workload(), n_requests=60, seed=1, profiles=profiles)
    split = split_dataset(ds.frame, seed=1)
    model = train_router_model(split.train, ds.version, random_state=1, n_estimators=20)
    policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
    rows = evaluate_policy(policy, split.test, ds.requests, profiles)
    console.print(f"[green]healthy[/green] — evaluated {len(rows)} synthetic requests end-to-end")


@dataset_app.command("validate")
def dataset_validate(
    n_requests: int = typer.Option(2000, help="Number of synthetic requests to generate."),
    seed: int = typer.Option(42),
) -> None:
    """Generate a dataset and validate there is no train/val/test leakage."""
    from neuralroute.training.dataset import build_dataset
    from neuralroute.training.split import split_dataset

    profiles = default_profiles()
    ds = build_dataset(default_workload(), n_requests, seed, profiles)
    split = split_dataset(ds.frame, seed=seed)
    train_ids = set(split.train["request_id"])
    val_ids = set(split.validation["request_id"])
    test_ids = set(split.test["request_id"])
    leak = (train_ids & val_ids) | (train_ids & test_ids) | (val_ids & test_ids)
    if leak:
        console.print(
            f"[red]LEAKAGE DETECTED: {len(leak)} request ids appear in multiple splits[/red]"
        )
        raise typer.Exit(1)
    console.print(
        f"[green]No leakage.[/green] dataset_version={ds.version} "
        f"train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}"
    )


@dataset_app.command("inspect")
def dataset_inspect(n_requests: int = typer.Option(500), seed: int = typer.Option(42)) -> None:
    """Print summary statistics of a generated dataset."""
    from neuralroute.training.dataset import build_dataset

    ds = build_dataset(default_workload(), n_requests, seed, default_profiles())
    table = Table(title=f"Dataset {ds.version}")
    table.add_column("model_id")
    table.add_column("mean_quality")
    table.add_column("success_rate")
    table.add_column("mean_cost_usd")
    for model_id, group in ds.frame.groupby("model_id"):
        table.add_row(
            model_id,
            f"{group['quality'].mean():.3f}",
            f"{group['success'].mean():.3f}",
            f"{group['cost_usd'].mean():.5f}",
        )
    console.print(table)


@app.command()
def train(
    n_requests: int = typer.Option(4000, help="Requests to generate for train/val/test."),
    seed: int = typer.Option(42),
    output_dir: str = typer.Option(
        "experiments/models/latest", help="Where to save the trained model."
    ),
) -> None:
    """Train NeuralRoute's router model on a freshly generated dataset."""
    from neuralroute.training.dataset import build_dataset
    from neuralroute.training.split import split_dataset
    from neuralroute.training.train import train_router_model

    profiles = default_profiles()
    ds = build_dataset(default_workload(), n_requests, seed, profiles)
    split = split_dataset(ds.frame, seed=seed)
    model = train_router_model(split.train, ds.version, random_state=seed)
    assert model.metadata is not None
    model.save(output_dir)
    console.print(f"[green]Trained model saved to {output_dir}[/green]")
    console.print(json.dumps(model.metadata.to_dict(), indent=2))


@app.command()
def evaluate(
    model_dir: str = typer.Option("experiments/models/latest"),
    n_requests: int = typer.Option(4000),
    seed: int = typer.Option(42),
) -> None:
    """Evaluate a saved model (retraining a fresh dataset with the same seed for the test split)."""
    from neuralroute.config.routing_config import RouterPolicyConfig
    from neuralroute.evaluation.harness import evaluate_policy, rows_to_frame
    from neuralroute.evaluation.metrics import compute_policy_metrics
    from neuralroute.models.router_model import RouterModel
    from neuralroute.routing.neural_policy import NeuralRoutePolicy
    from neuralroute.training.dataset import build_dataset
    from neuralroute.training.split import split_dataset

    profiles = default_profiles()
    ds = build_dataset(default_workload(), n_requests, seed, profiles)
    split = split_dataset(ds.frame, seed=seed)
    model = RouterModel.load(model_dir)
    policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
    rows = evaluate_policy(policy, split.test, ds.requests, profiles)
    frame = rows_to_frame(rows)
    m = compute_policy_metrics(frame, "neuralroute")
    console.print(json.dumps(m.to_dict(), indent=2))


@app.command()
def route(
    task_type: str = typer.Option("qa"),
    difficulty: float = typer.Option(0.5, min=0.0, max=1.0),
    length_tokens: int = typer.Option(200),
    model_dir: str = typer.Option("experiments/models/latest"),
) -> None:
    """Route a single synthetic request and print an explainable decision."""
    from neuralroute.config.routing_config import (
        RouterPolicyConfig,
        RoutingConstraints,
        UtilityWeights,
    )
    from neuralroute.models.router_model import RouterModel
    from neuralroute.routing.context import RoutingContext
    from neuralroute.routing.neural_policy import NeuralRoutePolicy
    from neuralroute.simulation.types import SimulatedRequest, TaskType

    profiles = default_profiles()
    model = RouterModel.load(model_dir)
    policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
    request = SimulatedRequest(
        request_id="cli-request",
        task_type=TaskType(task_type),
        difficulty=difficulty,
        length_tokens=length_tokens,
        requires_structured_output=False,
        ambiguity=0.2,
        multi_step=False,
        num_instructions=1,
        requested_output_tokens=180,
        domain="general",
    )
    context = RoutingContext(
        candidates=tuple(profiles.values()),
        constraints=RoutingConstraints(),
        utility_weights=UtilityWeights(),
    )
    decision = policy.decide(request, context)
    console.print(decision.explain())


@app.command()
def benchmark(
    config: str = typer.Option(
        None, help="YAML file with benchmark settings, such as configs/main.yaml."
    ),
    seed: int = typer.Option(None, help="Overrides the file. Default 42."),
    n_requests: int = typer.Option(None, help="Overrides the file. Default 4000."),
) -> None:
    """Reproduce the main benchmark: train NeuralRoute, evaluate every baseline, write evidence."""
    from neuralroute.config.benchmark_config import load_benchmark_config
    from neuralroute.experiments.scenarios import benchmark as benchmark_scenario

    try:
        settings = load_benchmark_config(config, seed=seed, n_requests=n_requests)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        console.print(f"[red]Invalid benchmark settings:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc

    engine = ExperimentEngine()
    result = engine.run(
        "main_benchmark",
        "benchmarks",
        settings.seed,
        {"config": config, "parameters": settings.model_dump(mode="json")},
        lambda _seed: benchmark_scenario.run_config(settings),
    )
    columns = (
        "policy_name",
        "mean_quality",
        "mean_cost_usd",
        "p95_latency_s",
        "fallback_rate",
        "mean_regret",
    )
    table = Table(title="NeuralRoute Benchmark")
    for col in columns:
        table.add_column(col)
    for row in result.metrics["comparison_table"]:
        table.add_row(
            *(f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in columns)
        )
    console.print(table)
    console.print("[green]Evidence written under evidence/benchmarks/main_benchmark_*.json[/green]")


@experiment_app.command("run")
def experiment_run(
    scenario: str = typer.Option(..., help=f"One of: {list(SCENARIO_CATEGORY)}"),
    seed: int = typer.Option(42),
) -> None:
    """Run a named experiment scenario and save its evidence artifact."""
    if scenario not in SCENARIO_CATEGORY:
        console.print(
            f"[red]Unknown scenario '{scenario}'. Choices: {list(SCENARIO_CATEGORY)}[/red]"
        )
        raise typer.Exit(1)
    mod = load_scenario(scenario)
    engine = ExperimentEngine()
    category = SCENARIO_CATEGORY[scenario]
    result = engine.run(scenario, category, seed, {"seed": seed}, lambda s: mod.run(seed=s))
    console.print(f"[green]{scenario} complete[/green] (runtime={result.metadata.runtime_s:.1f}s)")
    console.print(f"evidence/{category}/{scenario}_latest.json")


@experiment_app.command("list")
def experiment_list() -> None:
    """List saved experiment result artifacts."""
    engine = ExperimentEngine()
    table = Table(title="Experiment artifacts")
    table.add_column("category")
    table.add_column("path")
    for category in sorted(set(SCENARIO_CATEGORY.values())):
        for path in engine.list_results(category):
            table.add_row(category, str(path))
    console.print(table)


@experiment_app.command("inspect")
def experiment_inspect(
    category: str = typer.Argument(...), name: str = typer.Argument(...)
) -> None:
    """Print a saved experiment's metadata + metrics."""
    _, data = _read_artifact(category, name)
    typer.echo(json.dumps(data, indent=2))


@experiment_app.command("compare")
def experiment_compare(
    category: str = typer.Argument(...),
    names: list[str] = typer.Argument(..., help="Scenario names, or file names of older runs."),
    metric: str = typer.Option("mean_", help="Show metrics whose path contains this text."),
    show_all: bool = typer.Option(False, "--all", help="Show every metric."),
) -> None:
    """Print metrics for several experiment artifacts side by side."""
    artifacts = {name: _read_artifact(category, name)[1] for name in names}
    table = Table(title=f"Compare: {category}")
    table.add_column("metric", overflow="fold")
    for name in artifacts:
        table.add_column(name, justify="right", overflow="fold")
    for field in ("timestamp", "git_commit", "seed", "runtime_s"):
        values = (a["metadata"].get(field) for a in artifacts.values())
        table.add_row(field, *(_cell(v) for v in values), end_section=field == "runtime_s")

    flat = [flatten_metrics(a["metrics"]) for a in artifacts.values()]
    paths = list(dict.fromkeys(path for metrics in flat for path in metrics))
    shown = [p for p in paths if show_all or metric in p]
    for path in shown:
        table.add_row(path, *(_cell(m.get(path)) for m in flat))
    console.print(table)
    if not shown:
        console.print(f"No metric contains '{metric}'. Use --all to see every metric.")


def _cell(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _print_comparison(label: str, comparison: Comparison) -> None:
    verdict = "[green]reproduced[/green]" if comparison.ok else "[red]DIFFERS[/red]"
    console.print(f"{label}: {verdict}. {comparison.summary()}")
    for line in comparison.failures[:10]:
        console.print(f"  {line}", markup=False)
    if len(comparison.failures) > 10:
        console.print(f"  and {len(comparison.failures) - 10} more")


@experiment_app.command("reproduce")
def experiment_reproduce(
    category: str = typer.Argument(...), name: str = typer.Argument(...)
) -> None:
    """Re-run a saved experiment with its recorded settings and compare the
    results. Nothing in evidence/ is changed."""
    path, artifact = _read_artifact(category, name)
    console.print(f"Rerunning {path} with seed={artifact['metadata']['seed']}")
    comparison = compare_metrics(artifact["metrics"], rerun(artifact["metadata"]))
    _print_comparison(name, comparison)
    if not comparison.ok:
        raise typer.Exit(1)


@experiment_app.command("verify")
def experiment_verify(
    only: list[str] = typer.Option(None, help="Check just this result. Can be repeated."),
    markdown: str = typer.Option(None, help="Append a Markdown summary to this file."),
) -> None:
    """Re-run every published experiment and compare it with evidence/.
    Nothing in evidence/ is changed."""
    unknown = [name for name in only or [] if name not in PUBLISHED]
    if unknown:
        console.print(f"[red]Unknown results {unknown}. Choices: {list(PUBLISHED)}[/red]")
        raise typer.Exit(1)
    lines = ["| Experiment | Result | Details |", "|---|---|---|"]
    failed = False
    for name in only or PUBLISHED:
        _, artifact = _read_artifact(PUBLISHED[name], name)
        comparison = compare_metrics(artifact["metrics"], rerun(artifact["metadata"]))
        _print_comparison(name, comparison)
        verdict = "Reproduced" if comparison.ok else "**Differs**"
        lines.append(f"| `{name}` | {verdict} | {comparison.summary()} |")
        failed = failed or not comparison.ok
    if markdown:
        with Path(markdown).open("a") as f:
            f.write("\n".join(lines) + "\n")
    if failed:
        raise typer.Exit(1)


@model_app.command("inspect")
def model_inspect(model_dir: str = typer.Option("experiments/models/latest")) -> None:
    """Print metadata for a saved router model."""
    from neuralroute.models.router_model import RouterModel

    model = RouterModel.load(model_dir)
    assert model.metadata is not None
    console.print(json.dumps(model.metadata.to_dict(), indent=2))


@report_app.command("generate")
def report_generate(output: str = typer.Option("reports/latest_summary.md")) -> None:
    """Generate a human-readable Markdown summary from the latest evidence artifacts."""
    engine = ExperimentEngine()
    lines = ["# NeuralRoute — Evidence Summary", ""]
    for category in sorted(set(SCENARIO_CATEGORY.values())):
        results = engine.list_results(category)
        if not results:
            continue
        lines.append(f"## {category}")
        for path in results:
            data = json.loads(path.read_text())
            meta = data["metadata"]
            lines.append(f"- `{path.name}` (runtime={meta['runtime_s']:.1f}s, seed={meta['seed']})")
        lines.append("")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("\n".join(lines))
    console.print(f"[green]Wrote {output}[/green]")


if __name__ == "__main__":
    app()
