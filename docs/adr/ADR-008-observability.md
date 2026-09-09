# ADR-008: Observability

## Status
Accepted

## Context
Operators need to see routing decisions, model health, and constraint
violations without reading application code, and without any risk of raw
request content leaking into logs (section 35).

## Decision
- **Logging**: `structlog`, configured for JSON output
  (`observability/logging.py`). Call sites log structured fields
  (`request_id`, `selected_model`, `confidence`, `fallback`) — never a raw
  request body. `SimulatedRequest` itself never carries free text, so there
  is nothing to accidentally log; a future real-text adapter must route
  through `security.redaction.redact`/`content_hash` before anything touches
  a log line.
- **Metrics**: `prometheus_client` counters/histograms
  (`observability/metrics.py`) for routing decisions (by policy/model/
  fallback), confidence distribution, per-model request outcomes and
  latency, routing overhead (time in the decision pipeline, excluding model
  execution), and constraint violations. Exposed at `GET /metrics`.
- **Tracing**: OpenTelemetry API/SDK are declared dependencies for future
  span instrumentation across the request pipeline (feature extraction →
  routing → execution → fallback); v1 ships metrics and logging as the
  primary observability surface, with OTel wired at the dependency level
  rather than fully instrumented — documented as a limitation, not silently
  omitted.

## Consequences
- `/metrics` is safe to scrape in any environment: no request content is
  ever exposed through labels or logs.
- Routing overhead is measured separately from model execution latency,
  which is what the load-test evidence (`evidence/load_tests/`) uses to
  characterize NeuralRoute's own CPU cost independent of simulated model
  latency.
