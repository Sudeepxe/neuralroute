# ADR-006: Fallback architecture

## Status
Accepted

## Context
A request can fail to get a good outcome for several distinct reasons — no
candidate satisfies hard constraints, the selected candidate is unavailable
(circuit open), the selected candidate errors or times out at execution time,
or the router itself is unsure (ADR-005). These need distinct, inspectable
fallback reasons rather than a single generic "failed" state.

## Decision
Fallback is layered:
1. **Constraint fallback** — if no candidate is eligible after applying
   `RoutingConstraints` and circuit-breaker exclusions,
   `RoutingDecision.fallback_reason = "no_eligible_candidates"` and
   `selected_model = None`. The engine never silently violates a constraint
   by picking an ineligible model (verified by property tests in
   `tests/property`).
2. **Confidence fallback** (NeuralRoute only, ADR-005) —
   `fallback_reason = "low_confidence"`, resolved by picking the strongest
   eligible candidate.
3. **Execution fallback** — at the `ModelClient` layer, a failed/timed-out
   call is retried with bounded exponential backoff (`RetryPolicy`), within
   the request's `max_retries` and `deadline_s`; if
   retries are exhausted, a typed `RetriesExhaustedError` propagates to the
   caller (the API's `/infer` handler reports `success: false` rather than
   crashing).
4. **Circuit fallback** — a model whose circuit is open is excluded at
   eligibility time (layer 1), so execution fallback and confidence fallback
   never even see it.

## Consequences
- Every `RoutingDecision` and API `/infer` response carries enough
  structure to answer "why didn't this go where I expected" without reading
  logs.
- The outage experiment (`experiments/scenarios/outage.py`) exercises layers
  1 and 4 together: both NeuralRoute and the health-blind `static_rule`
  baseline stop selecting an outaged model once its circuit opens — this is
  infrastructure-level protection, not something specific to the learned
  policy.
