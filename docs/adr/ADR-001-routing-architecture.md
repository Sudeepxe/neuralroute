# ADR-001: Routing architecture

## Status
Accepted

## Context
NeuralRoute needs multiple interchangeable routing strategies (baselines and
a learned policy) that all share eligibility filtering, utility computation,
and explainability, without the routing engine depending on any specific
strategy's internals.

## Decision
All policies implement `RoutingPolicy.decide(request, context) ->
RoutingDecision` (`neuralroute.routing.policy`). Shared scoring logic
(`_score_candidates`) computes a `CandidateScore` per candidate — eligibility,
predicted quality, estimated cost/latency, failure probability, utility —
so every policy produces a structurally identical, explainable
`RoutingDecision`. `RoutingContext` carries constraints, utility weights, and
live health snapshots, decoupling policies from where that state comes from
(offline evaluation, the API's live `HealthRegistry`, or a scenario
experiment's synthetic clock).

## Consequences
- New baselines are cheap to add and automatically comparable in the
  evaluation harness.
- The learned policy (`NeuralRoutePolicy`) and baselines are evaluated with
  identical eligibility/utility/health-blending logic — differences in
  results are attributable to the *selection* strategy, not incidental
  plumbing differences.
- The Oracle policy is deliberately excluded from the shared production
  wiring (CLI/API never construct it) since it requires ground truth.
