# ADR-007: Experiment reproducibility

## Status
Accepted

## Context
Section 30/31 require every experiment to record enough metadata to be
reproduced, and the project's overall credibility depends on every reported
number tracing back to an actual run (section 47, "evidence-first").

## Decision
`neuralroute.experiments.runner.ExperimentEngine.run(name, category, seed,
config, fn)` wraps every scenario function. It records: a UUID experiment
id, UTC timestamp, git commit (best-effort via `git rev-parse HEAD`), the
seed, Python version, platform string, a snapshot of key dependency versions,
the caller-supplied config dict, and wall-clock runtime — then writes both a
timestamped and a `_latest` JSON artifact under `evidence/<category>/`. The
CLI's `experiment reproduce` command reads a saved artifact's settings back out,
re-runs the experiment and compares the results.

*Updated on 2026-12-28.* `experiment reproduce` used to overwrite the artifact it was
repeating, without comparing anything. It now writes nothing and fails if a value differs
by more than 0.01. `experiment verify` does this for every published result and runs in
CI. New artifacts also record whether the code had uncommitted changes.

Dataset identity is separately hashed (`training.dataset.dataset_version_hash`)
from `(workload, n_requests, seed, model_ids)`, and `RouterModel.metadata`
records `feature_version`, `dataset_version`, hyperparameters, and training
row count — so a trained model and the dataset it came from are both
independently identifiable.

## Consequences
- Every file under `evidence/` is self-describing: `cat` any `*_latest.json`
  and you can see exactly what produced it and re-run it.
- Git-commit capture is best-effort (`None` if not in a git repo or git is
  unavailable) rather than a hard failure, so experiments remain runnable
  standalone (e.g. inside the Docker image, which does not ship a `.git`
  directory). The evidence committed for v1.0.0 has no commit recorded (`null`).
