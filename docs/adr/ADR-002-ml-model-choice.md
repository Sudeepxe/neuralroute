# ADR-002: ML model choice

## Status
Accepted

## Context
The router needs to predict per-candidate expected task quality from request
features, and needs a confidence signal to gate low-quality predictions
(section 29 of the design brief). It should be interpretable and cheap
enough to retrain in an experiment loop that runs dozens of times per CI run.

## Decision
One `sklearn.ensemble.RandomForestRegressor` per candidate model
(`neuralroute.models.router_model.RouterModel`), trained on the 14-dimensional
feature vector to predict quality in `[0, 1]`. Confidence comes from the
*disagreement across trees* for a given prediction (std of per-tree
predictions), not a separate model — this is a well-known random-forest
uncertainty proxy and requires no extra training cost.

Cost and latency are **not learned**. They are computed deterministically
from the candidate's static profile and the request's token counts
(`neuralroute.simulation.outcome.expected_cost_latency`). This means a price
change (section 27 / `experiments/scenarios/price_shift.py`) changes routing
behavior immediately with no retraining, and it means the "no cost features"
/ "no latency features" ablations from the original brief do not apply to
this architecture (documented, not faked — see `ablations.py`).

## Alternatives considered
- **Gradient boosting (single multi-output model).** Rejected for v1: less
  natural per-candidate uncertainty estimate than a forest's per-tree
  variance; one-model-per-candidate is simpler to reason about and ablate.
- **Single ranking model over (request, candidate) pairs.** More naturally
  extensible to a variable candidate set, but adds complexity not justified
  by the fixed 3-candidate simulator in v1. Noted as future work.

## Consequences
- Quality prediction and utility computation are cleanly separable: swapping
  the utility function's weights, or changing candidate pricing, never
  requires retraining `RouterModel`.
- The confidence mechanism costs nothing extra to train, but ties confidence
  quality to forest size (`n_estimators=200` in the default config); see
  ADR-005.
