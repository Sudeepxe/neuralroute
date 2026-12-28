# NeuralRoute Architecture

## System overview

```mermaid
flowchart TD
    A[Request] --> B[Feature Extraction]
    B --> C[Candidate Model Set]
    C --> D[Eligibility / Constraints Filter]
    D --> E[Routing Policy: score + select]
    E --> F{Confidence sufficient?}
    F -- yes --> G[Selected Model]
    F -- no --> H[Confidence Fallback: strongest eligible model]
    G --> I[ModelClient: timeout/retry/circuit breaker]
    H --> I
    I --> J[Provider: Simulated or real adapter]
    J --> K[Outcome: quality, cost, latency, success]
    K --> L[Health Registry update]
    L --> D
    K --> M[Telemetry / Evidence]
```

## Layers

| Layer | Package | Responsibility |
|---|---|---|
| Simulation | `neuralroute.simulation` | Deterministic, seeded, executable model of request workloads and candidate-model behavior. The only source of "ground truth" in this repo. |
| Features | `neuralroute.features` | Versioned, deterministic mapping from a request to a fixed-order numeric feature vector. |
| Providers/Inference | `neuralroute.providers`, `neuralroute.inference` | Provider abstraction (`ModelProvider`), plus `ModelClient` (timeout, bounded retry with backoff, circuit breaker) and `HealthRegistry`/`ModelHealthTracker`. |
| Routing | `neuralroute.routing` | Utility function, constraint eligibility, baseline policies, the learned `NeuralRoutePolicy`, and the `RoutingDecision` explainability record. |
| Models | `neuralroute.models` | `RouterModel`: one `RandomForestRegressor` per candidate model, predicting expected quality; per-tree variance is the confidence signal. |
| Training | `neuralroute.training` | Dataset construction, grouped+stratified train/val/test split, model training. |
| Evaluation | `neuralroute.evaluation` | Offline evaluation harness (paired, same test set across policies), aggregate metrics (regret, oracle gap, latency/cost percentiles), bootstrap CIs, paired significance tests. |
| Experiments | `neuralroute.experiments` | `ExperimentEngine` (reproducibility metadata + evidence artifacts) and the seven scenario modules (benchmark, ablations, dataset size, distribution shift, degradation, outage, price shift). |
| API | `neuralroute.api` | FastAPI service: `/route`, `/infer`, `/models`, `/routing/{id}`, `/health`, `/ready`, `/metrics`. |
| CLI | `neuralroute.cli` | Typer CLI wrapping the same building blocks used by the API and experiments. |
| Observability | `neuralroute.observability` | Structured JSON logging (structlog), Prometheus metrics. |
| Security | `neuralroute.security` | Redaction helpers, request-bound validation. |

## Why a deterministic simulator instead of real model calls

Real proprietary model behavior is neither reproducible nor free. NeuralRoute's
research claims (regret, oracle gap, ablations, drift robustness) need a
ground truth that can be regenerated from a seed. Repeated runs on one machine
are identical. Across platforms and library versions, results can differ slightly. The simulator
(`neuralroute.simulation`) is executable configuration — three model
profiles (`local-cheap`, `local-balanced`, `local-strong`) with documented
quality/latency/cost/failure formulas (see `simulation/model_profiles.py`
and `simulation/outcome.py`) — not a table of invented numbers. See
ADR-003.

## Request pipeline detail

1. **Normalize** — API/CLI input is converted into a `SimulatedRequest`.
2. **Extract features** — `FeatureExtractor` produces a fixed 14-dimensional
   vector (`neuralroute.features.schema.FEATURE_NAMES`).
3. **Score candidates** — for each candidate model: predicted quality (from
   `RouterModel`, or a closed-form estimate for baselines), estimated cost
   and latency (closed-form, from the candidate's profile — see "cost/latency
   are not learned" in ADR-002), and a live failure probability blended from
   the profile's prior and the candidate's recent health.
4. **Eligibility filter** — hard constraints (`RoutingConstraints`) and an
   open circuit breaker both exclude a candidate outright, regardless of
   policy (`neuralroute.routing.constraints`).
5. **Select** — the policy picks the eligible candidate maximizing utility
   (`neuralroute.routing.utility`).
6. **Confidence gate** (NeuralRoute only) — if the chosen candidate's
   prediction has high variance across the forest, fall back to the
   strongest eligible model instead of trusting a noisy quality estimate
   (ADR-005).
7. **Execute** — `ModelClient` calls the provider with a bounded timeout,
   bounded exponential-backoff retries, and circuit-breaker accounting.
8. **Observe** — outcome feeds back into `HealthRegistry`, closing the loop
   for the next decision.

## Evaluation architecture

`evaluate_policy` (offline, i.i.d. requests) and `evaluate_policy_sequential`
(ordered stream with a live, time-aware `HealthRegistry`) both run every
policy against the *same* requests and *same* ground-truth outcomes, which is
what makes the paired statistical comparisons in `evaluation.statistics`
valid — see docs/research/report.md for methodology and results.
