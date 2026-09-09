# ADR-009: Security boundaries

## Status
Accepted

## Context
See `docs/security/threat-model.md` for the full threat model. This ADR
records the specific architectural boundaries chosen in response to it.

## Decision
- **Input bounds** (`security/validation.py`): `length_tokens`,
  `requested_output_tokens`, and `num_instructions` are bounded and checked
  at the API boundary before any routing/simulation work happens, returning
  HTTP 422 rather than doing unbounded work. Verified in
  `tests/api/test_api.py::test_route_rejects_oversized_request`.
- **No secrets in the repo**: `.env.example` ships only placeholders;
  `.gitignore` excludes `.env`; CI does not require any credential to run
  (the simulator needs none). Real-provider adapters, if added, must read
  credentials from environment variables only.
- **Bounded retries everywhere**: `ModelClient` never retries unboundedly
  (`RetryPolicy.max_attempts`), and any exception type from a provider —
  not just the expected `ProviderError` — is caught, classified, and counted
  toward that bound (see the malformed-provider test in
  `tests/unit/test_inference_client.py`), so an untrusted/misbehaving
  provider adapter cannot turn into an unbounded retry loop or an uncaught
  crash propagating to the API layer.
- **No raw content persistence**: see ADR-008.
- **Bind address**: the API binds `0.0.0.0` inside its container by design
  (that's what makes container port mapping work); this is a reviewed,
  intentional choice (`config/settings.py`, `# nosec B104`), not an
  oversight — network exposure is controlled by the container/orchestrator,
  not the app.

## Consequences
- A malicious or buggy client cannot force unbounded CPU/memory work through
  the `/route` or `/infer` endpoints.
- A misbehaving provider adapter cannot hang or crash the service; it can
  only exhaust its own bounded retry budget and open its own circuit
  breaker.
