# NeuralRoute Threat Model

Scope: the FastAPI service, CLI, and their shared library code. Out of
scope: infrastructure the project doesn't ship (reverse proxies, orchestrator
config, real external provider SDKs — a future adapter's own threat surface
is not covered here).

| Threat | Considered | Mitigation | Evidence |
|---|---|---|---|
| API abuse via oversized requests (resource exhaustion) | Yes | `security/validation.py` bounds `length_tokens`, `requested_output_tokens`, `num_instructions`; API returns 422 before routing work begins | `tests/api/test_api.py::test_route_rejects_oversized_request` |
| Unbounded retries against a failing/malicious provider | Yes | `RetryPolicy.max_attempts` is always finite; any exception type (not just `ProviderError`) is caught and counted toward the bound | `tests/unit/test_inference_client.py` |
| Malformed/unexpected provider response crashing the service | Yes | `ModelClient.execute` catches `Exception` broadly around `provider.invoke`, classifies it, and raises a typed `RetriesExhaustedError`/`CircuitOpenError` rather than letting an arbitrary exception propagate uncaught | `test_unexpected_exception_from_provider_does_not_crash_client_uncaught` |
| Denial of service via a single misbehaving candidate model | Yes | Circuit breaker (`inference/health.py`) removes a persistently failing candidate from eligibility for a cooldown period | `tests/unit/test_circuit_breaker.py`, `evidence/failure_cases/outage_latest.json` |
| Credential leakage | Yes | No credentials are required for the simulator; `.env.example` ships placeholders only; `.gitignore` excludes `.env`; a future real-provider adapter must read credentials from environment variables, never hardcode them | pre-push secret audit (see below) |
| Log/telemetry injection via request content | Yes | `SimulatedRequest` never carries free text; logs and Prometheus labels only ever carry structured, bounded fields (model ids, policy names, numeric scores) — never user-supplied strings interpolated raw | `observability/logging.py`, ADR-008 |
| Prompt injection | Partially applicable | NeuralRoute routes requests, it does not itself interpret model output as instructions; a future real-provider adapter that feeds model output back into any control-plane decision would need its own review — out of scope for v1, which never does this | ADR-009 |
| SSRF via provider integration | Considered, not yet applicable | `SimulatedProvider` makes no network calls. Any real provider adapter must be reviewed for SSRF before merging (fixed, not user-controlled, base URLs; no user-supplied URLs passed to an HTTP client) | N/A — no real adapter ships in v1 |
| Dependency vulnerabilities | Yes, open | CI runs `bandit`, which analyses this project's code and not its dependencies. `pyproject.toml` sets minimum versions only: there is no lockfile and no dependency vulnerability scan, so this threat is **not mitigated** in v1 | `.github/workflows/ci.yml` |
| Constraint bypass (routing to a blocked/over-budget model) | Yes | Eligibility filtering is shared by every policy (`routing/constraints.py`) and is the *only* path to selection — verified with property-based tests that no policy ever selects a blocked model or exceeds `max_cost_usd` | `tests/property/test_routing_invariants.py` |

## Explicitly out of scope for v1

- Authentication/authorization on the API (no multi-tenant deployment target
  yet; documented as future work, not silently assumed).
- Rate limiting (would sit in front of the service, e.g. at a gateway; not
  duplicated in-app for v1).
- Encryption at rest for persisted experiment artifacts (they contain no
  secrets or user content by construction).

## Pre-push secret audit

Before every push, the repository is scanned for API keys, tokens,
passwords, and private keys by
hand. No scan report is committed, and CI does not run a secret scanner.
