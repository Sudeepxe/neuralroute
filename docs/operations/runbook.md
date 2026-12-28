# Operations runbook

## Running locally

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
neuralroute train --n-requests 4000 --seed 42
uvicorn neuralroute.api.app:app --reload
```

## Running via Docker

```bash
docker compose up --build
curl http://localhost:8000/health
```

The container trains a fallback model at startup if
`experiments/models/latest` isn't present (logged as
`no_trained_model_found_training_fallback`); mount/bake a trained model into
the image for production use instead of relying on the fallback.

## Health checks

- `GET /health` — liveness (process is up).
- `GET /ready` — readiness (router model loaded, candidate ids known).
- `GET /metrics` — Prometheus scrape endpoint.

## Diagnosing a routing decision

```bash
curl -s -X POST localhost:8000/route -d '{"task_type":"code","difficulty":0.8}' \
  -H 'Content-Type: application/json' | jq
# or, after the fact:
curl -s localhost:8000/routing/<request_id> | jq
```

Every response includes the full candidate scoring table (eligibility,
predicted quality, cost, latency, utility) — see `RoutingDecision.explain()`
for the CLI's human-readable equivalent (`neuralroute route ...`).

## Circuit breaker recovery

A candidate whose circuit is open (`GET /models` → `circuit_open: true`)
will not receive traffic until its cooldown elapses and a half-open probe
succeeds. The first cooldown lasts 5 seconds, and each failed probe doubles it, up
to 60 seconds. Even with the circuit closed, NeuralRoute can keep avoiding the model
until its old failures expire, after 300 seconds by default. Lower
`NEURALROUTE_HEALTH_MAX_AGE_SECONDS` to return sooner, at the cost of testing a model
that is still down more often. There is no manual reset endpoint in v1 — this is a deliberate
scope cut (documented, not an oversight); restarting the process clears all
in-memory health state.

## Reproducing benchmark evidence

To check the published results without changing them:

```bash
neuralroute experiment verify                              # all of them
neuralroute experiment reproduce benchmarks main_benchmark # one of them
```

To create new evidence:

```bash
neuralroute experiment run --scenario benchmark --seed 42
neuralroute experiment run --scenario ablations --seed 42
neuralroute experiment run --scenario dataset_size --seed 42
neuralroute experiment run --scenario distribution_shift --seed 42
neuralroute experiment run --scenario degradation --seed 42
neuralroute experiment run --scenario outage --seed 42
neuralroute experiment run --scenario price_shift --seed 42
python scripts/load_test.py
python scripts/reproducibility_check.py  # runs the benchmark twice, verifies bit-identical results
```

Each scenario writes `evidence/<category>/<scenario>_latest.json` plus a timestamped
copy, and overwrites the committed `_latest.json`. The two scripts write only a
`_latest.json`.
