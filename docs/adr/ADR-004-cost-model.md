# ADR-004: Cost model

## Status
Accepted

## Context
Routing needs a cost estimate per (request, candidate) that is cheap to
compute at decision time (no model call) and that reacts immediately to
pricing changes.

## Decision
`cost_usd = (input_tokens / 1000) * cost_per_1k_input + (output_tokens /
1000) * cost_per_1k_output`, evaluated per candidate from its `ModelProfile`
(`simulation/outcome.expected_cost_latency`). Prices are explicit synthetic
parameters chosen to be directionally plausible across tiers (cheap <
balanced < strong), not sourced from or claimed to match any real provider's
current pricing (see README "Honesty / evidence policy"). `RoutingConstraints
.max_cost_usd` and `UtilityWeights.lambda_cost` are the two levers that turn
this estimate into routing behavior; `experiments/scenarios/price_shift.py`
is the evidence that both actually work (repricing changes model share;
tightening `max_cost_usd` changes it further and demonstrably lowers realized
cost).

## Consequences
- Cost changes need no model retraining (ADR-002) — this was an explicit
  design goal, and price_shift evidence confirms it.
- Because pricing is synthetic, no README/report claim compares NeuralRoute's
  dollar savings to any real provider's bill. Claims are relative
  (NeuralRoute vs. baselines under the same synthetic prices).
