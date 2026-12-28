"""Builds the data behind the browser demo.

    python demo/build_data.py           # write demo/site/data and demo/tests/parity.json
    python demo/build_data.py --check   # compare them with the current code and results

The router is the one from the main benchmark: 4,000 simulated requests, seed 42. Its trees
are saved for the browser together with the requests it is tested on. `parity.json` holds
this Python code's own decisions, which the JavaScript version must repeat.
Published numbers are copied from evidence/ and docs/research/.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "research"))

from supplementary_checks import AlwaysStrong, BatchedModel  # noqa: E402

from neuralroute.config.routing_config import (  # noqa: E402
    RouterPolicyConfig,
    RoutingConstraints,
    UtilityWeights,
)
from neuralroute.evaluation.harness import (  # noqa: E402
    evaluate_policy,
    evaluate_policy_sequential,
    rows_to_frame,
)
from neuralroute.evaluation.metrics import compute_policy_metrics  # noqa: E402
from neuralroute.experiments.scenarios.common import (  # noqa: E402
    build_and_train,
    oracle_ground_truth,
)
from neuralroute.experiments.scenarios.price_shift import _reprice_profiles  # noqa: E402
from neuralroute.features.schema import FEATURE_NAMES  # noqa: E402
from neuralroute.routing.baselines import (  # noqa: E402
    CheapestRouter,
    OracleRouter,
    StaticRuleRouter,
)
from neuralroute.routing.context import RoutingContext  # noqa: E402
from neuralroute.routing.neural_policy import (  # noqa: E402
    _CONFIDENCE_STD_SCALE,
    NeuralRoutePolicy,
)
from neuralroute.simulation.outcome import expected_quality, run_outcome  # noqa: E402
from neuralroute.simulation.types import SimulatedRequest, TaskType  # noqa: E402
from neuralroute.simulation.workload import default_workload, generate_requests  # noqa: E402

DATA = ROOT / "demo" / "site" / "data"
PARITY = ROOT / "demo" / "tests" / "parity.json"

SEED = 42
MODELS = ("local-cheap", "local-balanced", "local-strong")
TASKS = [t.value for t in TaskType]
STATUS = {None: 0, "timeout": 1, "provider_error": 2}

# The outage timeline of docs/research/recovery_with_expiry.py.
STREAM, OUTAGE_START, OUTAGE_END = 3900, 315, 585
HEALTH_WINDOW, COOLDOWN_S = 20, 10.0

# Settings that a visitor can choose, checked against Python.
BENCHMARKS = {
    "published": {},
    "no_fallback": {"threshold": 0.0},
    "cost_matters": {"cost": 25.0},
    "speed_matters": {"latency": 0.6},
    "strong_discount": {"strong_price": 0.15},
}
OUTAGES = [
    ("local-balanced", None),
    ("local-balanced", 60.0),
    ("local-balanced", 300.0),
    ("local-strong", 300.0),
    ("local-cheap", None),
]


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


# ---- The router and the requests -------------------------------------------------


def pack_forest(forest) -> dict:
    """Every tree in depth-first order. A node is a feature number (255 for a leaf) and a
    number (the threshold, or the leaf's prediction). The left child is always the next
    node, so the browser can rebuild the links without storing them."""
    features, numbers = [], []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        inner = np.flatnonzero(tree.children_left >= 0)
        assert (tree.children_left[inner] == inner + 1).all()
        # Requests are compared as 32-bit floats. Rounding a threshold down to the nearest
        # 32-bit float therefore never changes which way a request goes.
        threshold = tree.threshold.astype("<f4")
        above = threshold.astype(np.float64) > tree.threshold
        threshold[above] = np.nextafter(threshold[above], np.float32(-np.inf))
        leaf = tree.children_left < 0
        features.append(np.where(leaf, 255, tree.feature).astype(np.uint8))
        numbers.append(np.where(leaf, tree.value[:, 0, 0].astype("<f4"), threshold))
    return {
        "features": base64.b64encode(np.concatenate(features).tobytes()).decode(),
        "numbers": base64.b64encode(np.concatenate(numbers).astype("<f4").tobytes()).decode(),
    }


def request_row(r: SimulatedRequest) -> list:
    return [
        TASKS.index(r.task_type.value),
        round(r.difficulty, 9),
        r.length_tokens,
        r.requested_output_tokens,
        round(r.ambiguity, 9),
        r.num_instructions,
        int(r.multi_step),
        int(r.requires_structured_output),
    ]


def outcome_row(quality: float, latency: float, status: int) -> list:
    return [round(float(quality), 6), round(float(latency), 6), status]


def test_requests(scenario) -> tuple[list[SimulatedRequest], list]:
    test = scenario.split.test
    requests = [scenario.dataset.requests[i] for i in test["request_id"].unique()]
    seen = {
        (o.request_id, o.model_id): outcome_row(
            o.quality, o.latency_s, 0 if o.success else STATUS[o.failure_reason]
        )
        for o in test.itertuples()
    }
    rows = [request_row(r) + sum((seen[r.request_id, m] for m in MODELS), []) for r in requests]
    return requests, rows


def stream_outcomes(scenario, requests, target=None) -> dict:
    outcomes = {}
    for i, request in enumerate(requests):
        for model_id in MODELS:
            down = model_id == target and OUTAGE_START <= i < OUTAGE_END
            outcomes[request.request_id, model_id] = run_outcome(
                scenario.profiles[model_id],
                request,
                random.Random(f"outage:{SEED}:{request.request_id}:{model_id}"),
                failure_multiplier=5000.0 if down else 1.0,
            )
    return outcomes


def router_data(scenario) -> dict:
    weights = UtilityWeights()
    lengths = scenario.split.train["length_tokens"]
    return {
        "features": list(FEATURE_NAMES),
        "tasks": TASKS,
        "weights": {
            "cost": weights.lambda_cost,
            "latency": weights.lambda_latency,
            "failure": weights.lambda_failure,
        },
        "threshold": RouterPolicyConfig(policy_name="neuralroute").confidence_threshold,
        "confidence_scale": _CONFIDENCE_STD_SCALE,
        "trained_on": int(scenario.split.train["request_id"].nunique()),
        "longest_trained": int(lengths.max()),
        "models": [
            {
                "id": p.model_id,
                "tier": p.tier,
                "quality": [p.quality_for(TaskType(t)) for t in TASKS],
                "difficulty_sensitivity": p.difficulty_sensitivity,
                "latency_base": p.latency_base_s,
                "latency_per_token": p.latency_per_token_s,
                "cost_input": p.cost_per_1k_input,
                "cost_output": p.cost_per_1k_output,
                "failure": p.base_failure_prob,
                **pack_forest(scenario.model._estimators[p.model_id]),
            }
            for p in (scenario.profiles[m] for m in MODELS)
        ],
    }


# ---- Published numbers -----------------------------------------------------------


def published() -> dict:
    benchmark = read("evidence/benchmarks/benchmark_latest.json")["metrics"]
    extra = read("docs/research/supplementary_checks.json")
    by_seed = extra["reference_policies_by_seed"]
    keep = ("mean_quality", "mean_cost_usd", "p50_latency_s", "p95_latency_s", "mean_regret")
    gains = []
    for run in by_seed.values():
        policies = run["policies"]
        rules = policies["static_rule"]["mean_regret"]
        gains.append(1 - policies["neuralroute"]["mean_regret"] / rules)
    shift = read("evidence/drift/distribution_shift_latest.json")["metrics"]["results"]
    outage = read("evidence/failure_cases/outage_latest.json")["metrics"]["results"]
    price = read("evidence/cost/price_shift_latest.json")["metrics"]["results"]
    return {
        "requests": benchmark["n_test_requests"],
        "policies": {
            row["policy_name"]: {k: row[k] for k in keep} for row in benchmark["comparison_table"]
        },
        "always_strong": by_seed["42"]["policies"]["always_strong"],
        "regret_against_strong": by_seed["42"]["neuralroute_diff_ci95"][
            "regret_minus_always_strong"
        ],
        "easy_regret": {
            p: benchmark["difficulty_breakdown"][p][0]["mean_regret"]
            for p in ("static_rule", "neuralroute")
        },
        "regret_removed_by_seed": gains,
        "fallback_worse_in_seeds": sum(
            r["policies"]["neuralroute"]["mean_regret"]
            > r["policies"]["neuralroute_no_gate"]["mean_regret"]
            for r in by_seed.values()
        ),
        "shift_regret": {
            name: {p: shift[name][p]["mean_regret"] for p in ("static_rule", "neuralroute")}
            for name in ("no_shift", "severe_shift")
        },
        "degradation": read("evidence/drift/degradation_latest.json")["metrics"]["results"],
        "outage_success": {p: outage[p]["during_outage"]["success_rate"] for p in outage},
        "recovery": extra["recovery"]["target_model_share"]["neuralroute"],
        "strong_share_by_price": [
            price[s]["neuralroute"]["model_share"]["local-strong"]
            for s in ("baseline_prices", "strong_model_discount")
        ],
    }


# ---- Python's own answers --------------------------------------------------------


def neural(model, requests, **config) -> NeuralRoutePolicy:
    policy_config = RouterPolicyConfig(policy_name="neuralroute", **config)
    return NeuralRoutePolicy(BatchedModel(model, requests), policy_config)


def picks(rows) -> str:
    """One character per request: 0 cheap, 1 balanced, 2 strong, - nothing eligible."""
    return "".join(
        "-" if r.selected_model is None else str(MODELS.index(r.selected_model)) for r in rows
    )


def example_decisions(scenario) -> list:
    rng = random.Random(0)
    requests, limits = [], []
    for i in range(120):
        requests.append(
            SimulatedRequest(
                request_id=str(i),
                task_type=TaskType(rng.choice(TASKS)),
                difficulty=rng.randrange(21) / 20,
                length_tokens=rng.choice((8, 60, 200, 700, 3000)),
                requires_structured_output=rng.random() < 0.3,
                ambiguity=rng.randrange(11) / 10,
                multi_step=rng.random() < 0.3,
                num_instructions=rng.randint(1, 6),
                requested_output_tokens=rng.choice((16, 180, 600, 2000)),
                domain="general",
            )
        )
        limits.append(
            RoutingConstraints(
                max_cost_usd=rng.choice((None, None, 0.01, 0.002)),
                max_latency_s=rng.choice((None, None, 1.0, 0.4)),
                min_expected_quality=rng.choice((None, None, 0.5, 0.7)),
            )
        )
    policy = neural(scenario.model, requests)
    cases = []
    for request, limit in zip(requests, limits, strict=True):
        context = RoutingContext(
            candidates=tuple(scenario.profiles[m] for m in MODELS),
            constraints=limit,
            utility_weights=UtilityWeights(),
        )
        d = policy.decide(request, context)
        cases.append(
            {
                "request": request_row(request),
                "limits": [limit.max_cost_usd, limit.max_latency_s, limit.min_expected_quality],
                "selected": d.selected_model,
                "confidence": d.confidence,
                "fallback": d.fallback_reason,
                "rules": StaticRuleRouter().decide(request, context).selected_model,
                "models": [
                    [
                        c.predicted_quality,
                        c.estimated_cost_usd,
                        c.estimated_latency_s,
                        c.failure_probability,
                        c.utility,
                        c.exclusion_reason,
                        expected_quality(scenario.profiles[c.model_id], request),
                    ]
                    for c in d.candidates
                ],
            }
        )
    return cases


def benchmark_answers(scenario, requests, settings: dict) -> dict:
    price = {"local-strong": settings.get("strong_price", 1.0)}
    profiles = _reprice_profiles(scenario.profiles, price)
    test = scenario.split.test.copy()
    test["cost_usd"] *= test["model_id"].map(price).fillna(1.0)
    weights = UtilityWeights(
        lambda_cost=settings.get("cost", 2.0), lambda_latency=settings.get("latency", 0.15)
    )
    threshold = settings.get("threshold", 0.4)
    answers = {}
    for policy in (
        neural(scenario.model, requests, confidence_threshold=threshold),
        StaticRuleRouter(),
        CheapestRouter(),
        AlwaysStrong(),
        OracleRouter(oracle_ground_truth(test)),
    ):
        rows = evaluate_policy(
            policy,
            test,
            scenario.dataset.requests,
            profiles,
            utility_weights=weights,
        )
        m = compute_policy_metrics(rows_to_frame(rows), policy.name)
        answers[policy.name] = {
            "picks": picks(rows),
            "quality": m.mean_quality,
            "cost": m.mean_cost_usd,
            "p50": m.p50_latency_s,
            "p95": m.p95_latency_s,
            "regret": m.mean_regret,
            "success": m.success_rate,
            "fallback": m.fallback_rate,
        }
    return answers


def outage_answers(scenario, requests, target: str, max_age: float | None) -> dict:
    outcomes = stream_outcomes(scenario, requests, target)
    truth: dict = {r.request_id: {} for r in requests}
    for (request_id, model_id), o in outcomes.items():
        truth[request_id][model_id] = (o.quality, o.cost_usd, o.latency_s, o.success)
    answers = {}
    for policy in (neural(scenario.model, requests), StaticRuleRouter()):
        rows = evaluate_policy_sequential(
            policy,
            [r.request_id for r in requests],
            {r.request_id: r for r in requests},
            truth,
            scenario.profiles,
            health_window=HEALTH_WINDOW,
            circuit_cooldown_s=COOLDOWN_S,
            health_max_age_s=max_age,
        )
        answers[policy.name] = {
            "picks": picks(rows),
            "failed_during": sum(not r.success for r in rows[OUTAGE_START:OUTAGE_END]),
            "quality": sum(r.quality for r in rows) / len(rows),
        }
    return answers


# ---- Files -----------------------------------------------------------------------


def build() -> dict[Path, dict]:
    scenario = build_and_train(n_requests=4000, seed=SEED)
    requests, test_rows = test_requests(scenario)
    stream = generate_requests(default_workload(), STREAM, seed=SEED + 7777)
    healthy = stream_outcomes(scenario, stream)
    stream_rows = []
    for r in stream:
        row = request_row(r)
        for m in MODELS:
            o = healthy[r.request_id, m]
            row += outcome_row(o.quality, o.latency_s, STATUS[o.failure_reason])
        stream_rows.append(row)
    return {
        DATA / "router.json": router_data(scenario),
        DATA / "requests.json": {
            "test": test_rows,
            "stream": stream_rows,
            "outage": [OUTAGE_START, OUTAGE_END],
            "health_window": HEALTH_WINDOW,
            "cooldown": COOLDOWN_S,
        },
        DATA / "results.json": published(),
        PARITY: {
            "decisions": example_decisions(scenario),
            "benchmarks": {
                name: {"settings": s, "policies": benchmark_answers(scenario, requests, s)}
                for name, s in BENCHMARKS.items()
            },
            "outages": [
                {
                    "target": target,
                    "max_age": age,
                    "policies": outage_answers(scenario, stream, target, age),
                }
                for target, age in OUTAGES
            ],
        },
    }


def differences(new, old, where: str, tolerance: float) -> list[str]:
    """Where two JSON values differ by more than the tolerance."""
    if isinstance(new, dict) and isinstance(old, dict) and new.keys() == old.keys():
        pairs = [(k, new[k], old[k]) for k in new]
    elif isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        pairs = [(i, a, b) for i, (a, b) in enumerate(zip(new, old, strict=True))]
    elif isinstance(new, int | float) and isinstance(old, int | float):
        return [] if abs(new - old) <= tolerance else [f"{where}: {old} should be {new}"]
    else:
        return [] if new == old else [f"{where}: the content differs"]
    return [d for k, a, b in pairs for d in differences(a, b, f"{where}/{k}", tolerance)]


def check(files: dict[Path, dict]) -> list[str]:
    """Another computer can train slightly different trees, because floating-point rounding
    differs. So trees and single picks are not compared, and what they lead to may move
    as much as `neuralroute experiment verify` allows. Everything else must agree."""
    problems = []
    for path, new in files.items():
        name = path.name
        if not path.exists():
            problems.append(f"{name} is missing")
            continue
        old = json.loads(path.read_text())
        if path == PARITY:
            for part in ("benchmarks", "outages"):
                for data in (new, old):
                    runs = data[part].values() if part == "benchmarks" else data[part]
                    for run in runs:
                        for answer in run["policies"].values():
                            del answer["picks"]
                            if "failed_during" in answer:
                                answer["failed_during"] /= OUTAGE_END - OUTAGE_START
                problems += differences(new[part], old[part], f"{name}/{part}", 0.01)
        else:
            if name == "router.json":
                for data in (new, old):
                    for model in data["models"]:
                        del model["features"], model["numbers"]
            problems += differences(new, old, name, 2e-6 if name == "requests.json" else 1e-12)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the data behind the browser demo.")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    files = build()
    if args.check:
        problems = check(files)
        for problem in problems[:20]:
            print(problem)
        print(f"{len(problems)} differences" if problems else "The demo data is up to date.")
        return 1 if problems else 0
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, separators=(",", ":")) + "\n")
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
