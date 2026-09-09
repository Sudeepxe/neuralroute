# ADR-005: Confidence strategy

## Status
Accepted

## Context
A learned quality predictor will sometimes be wrong, especially on requests
unlike its training distribution (see distribution-shift evidence). Blindly
trusting the argmax-utility candidate risks a "confidently wrong" routing
decision. Section 29 asks for confidence-aware routing with a defined
fallback.

## Decision
Confidence for the selected candidate is derived from the standard deviation
of that candidate's per-tree quality predictions in its `RandomForestRegressor`
(ADR-002): `confidence = clip(1 - std / STD_SCALE, 0, 1)`, with
`STD_SCALE = 0.18` chosen from the empirical std distribution observed in
early ablation runs. If `confidence < confidence_threshold` (default `0.4`,
`RouterPolicyConfig.confidence_threshold`), NeuralRoute falls back to the
**strongest eligible candidate by declared tier** rather than the
highest-raw-utility candidate (`NeuralRoutePolicy._safest_eligible`) — trading
some quality/cost efficiency for a bounded worst case when the model is
unsure.

## Evidence
`experiments/scenarios/ablations.py`'s `no_confidence_gate` variant
(threshold forced to 0, i.e. never fall back) is measurably worse on mean
quality than the full policy on the held-out test set (see
`evidence/ablations/ablations_latest.json` and docs/research/report.md) —
a small but real effect confirming the mechanism helps rather than just
adding overhead. The distribution-shift experiment shows the confidence
mechanism's fallback rate rising under increasing shift (from the "no_shift"
to "severe_shift" scenarios), which is the intended behavior: NeuralRoute
should recognize it is further out of distribution and lean on the safe
fallback more often.

## Consequences
- Confidence quality is bounded by forest size and training data volume;
  the dataset-size experiment shows this doesn't straightforwardly improve
  with more data at the scales tested (documented as a limitation, not
  hidden).
- `STD_SCALE` is a hand-tuned constant, not learned — a documented
  simplification for v1.
