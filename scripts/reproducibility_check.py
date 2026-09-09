"""Runs the main benchmark scenario twice with the same seed and verifies
the results are numerically identical, then writes the comparison as real
evidence. This is what backs the "reproducible" claim in the README/report
— not an assertion, an executed check.

Usage: .venv/bin/python scripts/reproducibility_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

from neuralroute.experiments.scenarios import benchmark

_SEED = 42
_N_REQUESTS = 1500


def _flatten_comparison_table(result: dict) -> dict[str, dict]:
    return {row["policy_name"]: row for row in result["comparison_table"]}


def main() -> dict:
    run1 = benchmark.run(seed=_SEED, n_requests=_N_REQUESTS)
    run2 = benchmark.run(seed=_SEED, n_requests=_N_REQUESTS)

    t1 = _flatten_comparison_table(run1)
    t2 = _flatten_comparison_table(run2)

    mismatches = []
    for policy in t1:
        for metric, value1 in t1[policy].items():
            value2 = t2[policy][metric]
            if value1 != value2:
                mismatches.append(
                    {"policy": policy, "metric": metric, "run1": value1, "run2": value2}
                )

    return {
        "seed": _SEED,
        "n_requests": _N_REQUESTS,
        "dataset_version_run1": run1["dataset_version"],
        "dataset_version_run2": run2["dataset_version"],
        "dataset_versions_match": run1["dataset_version"] == run2["dataset_version"],
        "policies_compared": sorted(t1.keys()),
        "metrics_compared_per_policy": len(next(iter(t1.values()))),
        "mismatches": mismatches,
        "fully_reproducible": len(mismatches) == 0
        and run1["dataset_version"] == run2["dataset_version"],
    }


if __name__ == "__main__":
    result = main()
    print(json.dumps(result, indent=2, default=str))
    out_path = Path("evidence/reproducibility/determinism_check_latest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str))
    if not result["fully_reproducible"]:
        raise SystemExit(1)
