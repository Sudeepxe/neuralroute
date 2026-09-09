# NeuralRoute

Learning-based multi-model inference routing and optimization system.

> **Status:** v1.0.0. See `CHANGELOG.md` for what has shipped and
> `docs/research/report.md` for full, evidence-backed findings and
> limitations.

## Headline result (from `evidence/benchmarks/benchmark_latest.json`, n=601, seed=42)

| Policy | Quality | Mean regret | Oracle gap |
|---|---|---|---|
| static_rule (best non-learned baseline) | 0.661 | 0.078 | 0.078 |
| **neuralroute** | **0.776** | **0.044** | 0.044 |
| oracle (offline upper bound) | 0.772 | 0.000 | 0.000 |

NeuralRoute closes 87% of the regret gap between the best hand-written
baseline and the offline oracle upper bound, at roughly 2x the average cost
of `static_rule` (utility trade-off is configurable via
`UtilityWeights.lambda_cost`). Full comparison table, statistical
significance tests, ablations, distribution-shift/degradation/outage/
price-shift results, and honestly-reported limitations (including where
NeuralRoute's advantage shrinks or a dataset-size experiment showed no clear
benefit from more data) are in `docs/research/report.md` — read that before
citing any number from this project.

## What this is

NeuralRoute is a production-quality inference **routing** system: given a
request and a set of candidate language models, it learns to pick the model
that maximizes a configurable utility over quality, cost, latency, and
reliability — rather than always calling the biggest/most expensive model or
following a hand-written if/else rule.

It is **not** a chatbot, an API wrapper, or a UI demo. The interesting part
is the decision layer: feature extraction → learned quality estimation per
candidate model → confidence-aware utility optimization → constrained
selection → execution with retries/circuit-breaking/fallback → measurement.

## Honesty / evidence policy

Every quantitative claim in this README and in `docs/research/` is backed by
a checked-in artifact under `evidence/` produced by actually running the
code — see the reproducibility command below. Numbers are never hand-written
into documentation. Where a policy underperforms NeuralRoute, or NeuralRoute
underperforms a simpler baseline in some regime, that is reported too
(section "Known limitations").

All benchmark results in this repository come from a **deterministic local
simulator** (`neuralroute.simulation`) with executable, versioned model
profiles — not real proprietary model behavior. This lets the whole system,
including the ML training pipeline, be evaluated reproducibly without paid
external API calls. Optional real-provider adapters can be added behind the
same `ModelProvider` interface; none are wired in by default and none were
used to produce the results in this repository.

## Quickstart

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

neuralroute doctor
neuralroute dataset validate --config configs/main.yaml
neuralroute train --config configs/main.yaml
neuralroute benchmark --config configs/main.yaml --seed 42
```

## Reproducing the main benchmark

```bash
neuralroute benchmark --config configs/main.yaml --seed 42
```

This regenerates the simulated dataset, trains NeuralRoute's router, runs
every baseline policy over the same held-out test split, and writes
structured results to `evidence/benchmarks/`.

## Architecture

See `docs/architecture/` for diagrams and `docs/adr/` for the reasoning
behind major design decisions (routing architecture, model choice, simulator
design, cost model, confidence strategy, fallback architecture,
reproducibility, observability, security boundaries).

## Limitations

See `docs/research/report.md` ("Limitations") for a full account. In short:
results are measured against a synthetic simulator, not real proprietary
models; the learned router is only as good as the simulator's fidelity; and
this is a single-repo research/engineering project, not a deployed service.

## License

MIT — see `LICENSE`.
