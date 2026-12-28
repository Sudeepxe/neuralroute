# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

No published result changed.

### Added
- `neuralroute experiment verify` repeats every published experiment and compares it with
  `evidence/`.
- `max_retries` and `deadline_s` on `/infer`, and a `failure_kind` in its response.
- `NEURALROUTE_HEALTH_MAX_AGE_SECONDS`: errors older than this no longer count against a
  model. The API uses 300 seconds, so a recovered model wins back traffic sooner.
- A browser demo in `demo/`, tested against the Python router.
- `uv.lock`, a security workflow, a benchmark workflow and Dependabot.

### Changed
- `experiment reproduce` compares results and no longer overwrites the saved ones.
- `experiment compare` shows metrics.
- Predictions read the fitted trees directly. The numbers are identical and much faster.
- The Docker image installs the locked versions. Compose publishes the port on the local
  machine only.

### Fixed
- `benchmark --config` loads the file instead of only recording its path.
- `experiment reproduce` works for `main_benchmark`.
- The circuit breaker's first wait is the configured 5 seconds, not 10.
- A cancelled call during recovery no longer blocks a model until the service restarts.

### Removed
- `orjson`, which no code used and which has known vulnerabilities without a fix.

## [1.0.0] — 2026-09-09

### Added
- Deterministic local simulation environment (`neuralroute.simulation`):
  three candidate model profiles, seeded request/workload generation,
  executable quality/cost/latency/failure outcome model.
- Versioned feature extraction (`neuralroute.features`).
- Inference layer: provider abstraction, `ModelClient` with timeout, bounded
  retry with exponential backoff, and per-model circuit breaker
  (`neuralroute.inference`, `neuralroute.providers`).
- Routing layer: shared utility/constraint/eligibility logic, five baseline
  policies (Random, Cheapest, Fastest, Static-Rule, offline-only Oracle),
  and NeuralRoute's learned, confidence-aware policy
  (`neuralroute.routing`).
- Learned quality model: one `RandomForestRegressor` per candidate model
  with per-tree-variance confidence (`neuralroute.models`).
- Training/dataset pipeline with grouped, stratified, leakage-free
  train/val/test splitting (`neuralroute.training`).
- Offline evaluation harness (paired, same-test-set-across-policies) and
  sequential (live-health) evaluation, aggregate metrics (regret, oracle
  gap, cost/latency percentiles, reliability), bootstrap confidence
  intervals, and paired statistical comparisons
  (`neuralroute.evaluation`).
- Experiment engine with full reproducibility metadata, and seven scenario
  experiments: main benchmark, feature/mechanism ablations, dataset-size
  scaling, distribution shift, model degradation, outage, and price shift
  (`neuralroute.experiments`).
- FastAPI service (`/health`, `/ready`, `/route`, `/infer`, `/models`,
  `/models/{id}`, `/routing/{id}`, `/metrics`) and a Typer CLI covering
  init/doctor/health, dataset validate/inspect, train/evaluate/route/
  benchmark, and the full experiment/model/report command surface.
- Structured JSON logging, Prometheus metrics, OpenTelemetry dependency
  wiring (`neuralroute.observability`).
- Input validation and redaction helpers at the API boundary
  (`neuralroute.security`).
- Unit, property-based (Hypothesis), integration, API, and CLI test suites;
  a controlled in-process load test script; Docker/Compose; GitHub Actions
  CI (lint, type check, security scan, tests, deterministic smoke
  benchmark, Docker build+health check).
- Architecture docs, 9 ADRs, a threat model, an operations runbook, and an
  evidence-first research report (`docs/`).
