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
*Corrected on 2026-12-28. An earlier version said the evidence confirmed this
mechanism helps. It does not.*

- `experiments/scenarios/ablations.py`'s `no_confidence_gate` variant (threshold
  forced to 0, i.e. never fall back) loses 0.0008 of mean quality but has *lower*
  mean regret: 0.0384 against 0.0443 with the gate
  (`evidence/ablations/ablations_latest.json`). Over ten seeds the gate was worse
  on regret in eight (`docs/research/supplementary_checks.json`).
- In the distribution-shift experiment the fallback rate rises from 8.5% with no
  shift to 10.5% with moderate shift, then drops to 6.3% with severe shift. It is
  not a reliable sign that requests are out of distribution.

The decision stands for v1, but calibrating or removing the gate is open work.

## Consequences
- Confidence quality is bounded by forest size and training data volume;
  the dataset-size experiment shows this doesn't straightforwardly improve
  with more data at the scales tested (documented as a limitation, not
  hidden).
- `STD_SCALE` is a hand-tuned constant, not learned — a documented
  simplification for v1.
