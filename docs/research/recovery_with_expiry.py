"""How quickly does NeuralRoute return to a recovered model when old errors expire?

    python docs/research/recovery_with_expiry.py

Repeats the `recovery` check of supplementary_checks.py: one model is down for 270
requests, then healthy for 3,315. Only the age limit on the error window changes.
`none` is the published behaviour. The API uses 300 seconds. The simulated clock
advances one second per request, so 300 seconds here means 300 requests.

Writes recovery_with_expiry.json next to this file. Takes about a minute.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from supplementary_checks import neural

from neuralroute.evaluation.harness import evaluate_policy_sequential
from neuralroute.experiments.scenarios.common import build_and_train
from neuralroute.simulation.outcome import run_outcome
from neuralroute.simulation.workload import default_workload, generate_requests

TARGET = "local-balanced"
N, START, END, BIN = 3900, 315, 585, 300
SEEDS = (42, 1, 2, 3, 4)
AGE_LIMITS = (None, 60.0, 300.0, 900.0)
OUT = Path(__file__).with_suffix(".json")


def run_seed(seed: int) -> dict:
    scenario = build_and_train(n_requests=3000, seed=seed)
    requests = generate_requests(default_workload(), N, seed=seed + 7777)
    truth: dict = {}
    for i, request in enumerate(requests):
        truth[request.request_id] = {}
        for model_id, profile in scenario.profiles.items():
            down = model_id == TARGET and START <= i < END
            o = run_outcome(
                profile,
                request,
                random.Random(f"outage:{seed}:{request.request_id}:{model_id}"),
                failure_multiplier=5000.0 if down else 1.0,
            )
            truth[request.request_id][model_id] = (o.quality, o.cost_usd, o.latency_s, o.success)

    policy = neural(scenario.model, requests)
    results = {}
    for age in AGE_LIMITS:
        rows = evaluate_policy_sequential(
            policy,
            [r.request_id for r in requests],
            {r.request_id: r for r in requests},
            truth,
            scenario.profiles,
            health_window=20,
            health_max_age_s=age,
        )
        picked = [r.selected_model == TARGET for r in rows]
        after = rows[END:]
        results["none" if age is None else f"{age:.0f}s"] = {
            "share_before_outage": sum(picked[:START]) / START,
            "share_after_outage_by_300": [
                sum(picked[i : i + BIN]) / BIN for i in range(END, N - BIN + 1, BIN)
            ],
            "failed_during_outage": sum(not r.success for r in rows[START:END]),
            "after_outage": {
                "mean_quality": sum(r.quality for r in after) / len(after),
                "mean_cost_usd": sum(r.cost_usd for r in after) / len(after),
                "mean_regret": sum(r.regret for r in after) / len(after),
            },
        }
    return results


def main() -> None:
    result = {
        "outage_requests": [START, END],
        "n_requests": N,
        "by_seed": {seed: run_seed(seed) for seed in SEEDS},
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
