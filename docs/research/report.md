# NeuralRoute Research Report

All numbers below are read directly from `evidence/*/*_latest.json`, produced
by `neuralroute experiment run --scenario <name> --seed 42` on 2026-09-09.
Reproduce with the commands in `docs/operations/runbook.md`. Nothing here is
hand-estimated.

**Corrected on 2026-12-28.** A check against the evidence files fixed several
statements in this report: the share of regret recovered (43%, not 87%), two
sample sizes, the direction of one ablation, the effect of the confidence
fallback, and the explanation of recovery after an outage. Section 10 also gained
a comparison with always using the strongest model, from
[`supplementary_checks.json`](supplementary_checks.json).

## 1. What problem does NeuralRoute solve?

Given a request and a set of candidate models with different quality/cost/
latency/reliability characteristics, choose the model that maximizes a
configurable utility, under hard constraints, using a decision that reacts
to live model health — rather than always using the strongest (expensive,
slow) model or a fixed rule.

## 2. Why is static routing insufficient?

The `static_rule` baseline (difficulty/task-type thresholds → tier) is
price-blind, health-blind at the *selection* layer (it only loses access to
a model once its circuit opens, an infrastructure-level protection shared by
all policies), and non-adaptive. Evidence:

- **Price-blindness** (`evidence/cost/price_shift_latest.json`): discounting
  `local-strong`'s price by 85% leaves `static_rule`'s model-share
  *identical* across all three pricing scenarios (`local-balanced: 0.554,
  local-strong: 0.284, local-cheap: 0.162` in every scenario), while
  NeuralRoute shifts share to `local-strong` from 72.5% to 85.4% and its
  mean quality rises from 0.763 to 0.785.
- **Health-blindness under gradual degradation**
  (`evidence/drift/degradation_latest.json`): as `local-balanced`'s quality/
  latency/failure rate worsen over a request stream, `static_rule`'s traffic
  share to it *increases slightly* (54.5% → 58.75%) and its mean quality
  collapses (0.574 → 0.416). NeuralRoute's share to the same model drops
  (14.75% → 9.75%) and its quality is comparatively stable (0.769 → 0.745).

## 3. What baselines are used?

Random, Cheapest, Fastest, Static-Rule, and an offline-only Oracle (ground
truth, never wired into production paths) — `neuralroute.routing.baselines`.

## 4. What learning method is used?

One `RandomForestRegressor` per candidate model predicting expected quality
from a 14-dimensional request feature vector; confidence from per-tree
prediction variance. Utility (quality vs. cost vs. latency vs. failure risk)
is a separate, linear, documented function — not learned. See ADR-002.

## 5. What data is used?

A deterministic local simulator (`neuralroute.simulation`), not real
proprietary models. See "Honesty" in the README and ADR-003. All reported
numbers are from this simulator.

## 6. How is leakage prevented?

Grouped + stratified splitting on `request_id` (`training/split.py`): every
row for a request (one per candidate model) lands in exactly one split.
Verified both by an assertion in `split_dataset` and by
`neuralroute dataset validate` / `tests/integration/test_end_to_end_pipeline
.py::test_no_train_test_leakage`.

## 7. How is quality measured?

Deterministic, executable scoring inside the simulator
(`simulation/outcome.run_outcome`): a per-tier, per-task-type base quality,
penalized by difficulty/ambiguity/multi-step/structured-output factors, plus
seeded Gaussian noise, clipped to `[0, 1]`. No LLM judge is used in v1 — this
keeps every quality number deterministic and reproducible, at the cost of
not validating against real task correctness (see Limitations).

## 8. How are cost and latency measured?

Closed-form from each candidate's static profile and the request's token
counts (`simulation/outcome.expected_cost_latency` for the noise-free
estimate used in routing decisions; `run_outcome`'s noisy version for
simulated realized latency). See ADR-004.

## 9. How is regret defined?

Per request: `regret = max(0, oracle_utility - actual_utility)`, where
`oracle_utility` is the best utility achievable among candidates eligible
under the **same constraints as the evaluated policy**, computed from
ground-truth outcomes (`evaluation/harness.py`). This means a
cost-constrained policy's regret is relative to the best outcome achievable
*within its own budget*, not the global unconstrained optimum — comparing
regret figures across policies with different constraint sets (e.g. plain
`neuralroute` vs. `neuralroute_cost_constrained`) is therefore not
apples-to-apples; comparing within a fixed constraint set is.

## 10. Does NeuralRoute outperform baselines?

Yes, on the main benchmark (`evidence/benchmarks/benchmark_latest.json`,
n=601 held-out test requests, seed=42):

| Policy | Quality | Cost ($) | p50 lat (s) | p95 lat (s) | Fallback | Mean regret | Oracle gap |
|---|---|---|---|---|---|---|---|
| cheapest | 0.309 | 0.00014 | 0.254 | 0.353 | 0.000 | 0.351 | 0.351 |
| fastest | 0.309 | 0.00014 | 0.254 | 0.353 | 0.000 | 0.351 | 0.351 |
| random | 0.569 | 0.00555 | 0.616 | 1.906 | 0.000 | 0.171 | 0.171 |
| static_rule | 0.661 | 0.00551 | 0.676 | 1.875 | 0.000 | 0.078 | 0.078 |
| **neuralroute** | **0.776** | 0.01072 | 1.425 | 1.941 | 0.130 | **0.044** | 0.044 |
| oracle (upper bound) | 0.772* | 0.00887 | 1.296 | 1.903 | 0.000 | 0.000 | 0.000 |

\* Oracle's realized quality (0.772) is slightly below NeuralRoute's (0.776)
because Oracle maximizes *utility* (quality net of cost/latency/failure
penalties), not raw quality — it will sometimes accept a cheaper, slightly
lower-quality model when that has higher utility. This is expected, not a
bug: NeuralRoute's utility (0.776's corresponding utility) is still below
Oracle's by construction (mean regret 0.044 > 0), it just happens to win on
the *quality* column alone in this run.

Paired comparisons (n=601, Wilcoxon signed-rank tests, with bootstrap intervals
from 2000 resamples) find quality and regret differences significant at p < 0.05
for every baseline in this table (effect sizes r = 0.34–0.87; see
`evidence/benchmarks/benchmark_latest.json` → `statistical_comparisons`).
NeuralRoute recovers 43% of the gap between `static_rule` and Oracle on mean
regret ((0.0778 − 0.0443) / 0.0778). Almost all of that comes from easy requests,
where regret falls from 0.144 to 0.023. On medium (0.066 vs. 0.066) and hard
(0.006 vs. 0.007) requests the two policies are level.

**Always using the strongest model is missing from this table.** Added later on the
same split, it reaches higher quality (0.805) at higher cost ($0.0142) with mean
regret 0.057. NeuralRoute's regret is 0.013 lower, but the 95% interval (−0.031 to
0.005) includes zero. Over ten seeds NeuralRoute had the lower regret in nine.

**Cost is not free**: NeuralRoute's mean cost ($0.0107) is roughly 2x
`static_rule`'s ($0.0055) — it buys quality by spending more on average,
which the utility function's `lambda_cost` weight explicitly trades off
against; a cost-constrained variant (`experiments/scenarios/price_shift.py`)
trades this back (quality 0.47, cost $0.0009 under a tight $0.0025 budget in
the baseline-price scenario).

## 11. Under what conditions does it fail (or lose ground)?

- **Confidence-gated fallback has real overhead**: 13% of test requests
  trigger the low-confidence fallback in the main benchmark, meaning
  NeuralRoute is explicitly declining to trust its own top pick for roughly
  1 in 8 requests and falling back to the strongest eligible model instead.
  Removing the fallback lowers mean regret from 0.044 to 0.038 (§15).
- **Severe distribution shift erodes its advantage almost entirely** (§12
  below).
- **Dataset-size scaling is flat-to-slightly-negative, not monotonically
  positive** (§14 below) — a genuinely surprising result reported as-is.
- **Feature ablations show small, sometimes counter-intuitive effects**
  (§15 below): removing the structured-output flag very slightly *improved*
  held-out quality in this run (+0.0007), and every ablated variant had lower
  regret than the full model. The differences are small and were not tested for
  significance.

## 12. How robust is it to distribution shift?

`evidence/drift/distribution_shift_latest.json` (train on a fixed workload,
evaluate on no/mild/moderate/severe shift, n=1200 eval requests per
scenario):

| Scenario | NeuralRoute quality | NeuralRoute regret | Static quality | Static regret | NR fallback rate |
|---|---|---|---|---|---|
| no_shift | 0.776 | 0.038 | 0.638 | 0.096 | 0.085 |
| mild_shift | 0.772 | 0.033 | 0.668 | 0.070 | 0.089 |
| moderate_shift | 0.765 | 0.032 | 0.703 | 0.050 | 0.105 |
| severe_shift | 0.744 | 0.028 | 0.729 | 0.034 | 0.062 |

NeuralRoute's regret advantage over `static_rule` shrinks from a 0.058 gap
(no shift) to a 0.006 gap (severe shift) — a roughly 10x narrowing.
NeuralRoute still wins throughout this range, but the margin that justifies
its added complexity and cost is largely gone under severe shift. Fallback
rate does not monotonically track shift severity (it dips at severe_shift
rather than continuing to climb) — plausibly because "severe" shift here
increases average request difficulty enough that even a low-confidence
routing decision has less headroom for error against a more uniformly hard
workload; this is a hypothesis, not a verified mechanism, and is flagged as
worth further investigation rather than asserted as fact.

## 13. What happens during model degradation?

See §2 above — `evidence/drift/degradation_latest.json`. NeuralRoute's
traffic share to a degrading model drops (14.75% → 9.75%) as it degrades;
`static_rule`'s does not (54.5% → 58.75%). This is driven by
`RoutingContext.failure_probability_for` blending live health into utility
— a mechanism NeuralRoute uses and `static_rule` does not, by construction
(ADR-001's shared context makes this an apples-to-apples comparison of
*policy* behavior, not incidental plumbing).

## 14. How sensitive is it to training data size?

`evidence/benchmarks/dataset_size_latest.json` (10/25/50/75/100% of 2800
training requests, same 601 test requests throughout):

| Train % | Train requests | Quality | Regret | Fallback rate |
|---|---|---|---|---|
| 10% | 280 | 0.785 | 0.040 | 0.105 |
| 25% | 700 | 0.782 | 0.045 | 0.155 |
| 50% | 1400 | 0.775 | 0.053 | 0.176 |
| 75% | 2100 | 0.773 | 0.049 | 0.148 |
| 100% | 2800 | 0.776 | 0.044 | 0.130 |

**This is flat, not a clear learning curve** — quality does not
monotonically improve with more data, and the 10% run is nominally the best
on quality. This is reported honestly rather than smoothed over. The most
plausible explanation is that a 14-dimensional feature space over a
relatively low-complexity synthetic task saturates a 200-tree random forest
with only a few hundred training rows; demonstrating a real data-scaling
benefit would need either a harder/higher-dimensional simulated task or
substantially more training data than tested here. This is flagged as a
concrete limitation of the current experimental design, not evidence that
more data never helps.

## 15. Which features matter?

`evidence/ablations/ablations_latest.json` (n=4000 requests, 3-way split):

| Ablation | Quality | Δ vs full | Regret | Fallback rate |
|---|---|---|---|---|
| full_features | 0.7764 | — | 0.0443 | 0.130 |
| no_difficulty_ambiguity | 0.7738 | −0.0026 | 0.0369 | 0.093 |
| no_length_features | 0.7724 | −0.0040 | 0.0398 | 0.075 |
| no_task_type_features | 0.7746 | −0.0018 | 0.0421 | 0.121 |
| no_structured_output_flag | 0.7771 | +0.0007 | 0.0398 | 0.128 |
| no_confidence_gate | 0.7757 | −0.0008 | 0.0384 | 0.000 |

Every measured effect is small (≤0.4 percentage points of quality) at this
data scale — none of the individual feature groups tested is load-bearing on
its own, which itself is informative: the model's predictive power is fairly
redundant across feature groups rather than concentrated in one. The
`no_confidence_gate` row shows that the confidence mechanism (ADR-005) does not
pay for itself here. It adds 0.0008 to quality, but mean regret is higher with it
(0.0443) than without it (0.0384), because the strongest model costs more and is
slower. In the supplementary checks it was worse on regret in 8 of 10 seeds.

**Not applicable / not tested**: "no cost features" and "no latency
features" from the original ablation list do not apply to this architecture
— cost and latency are not learned inputs (ADR-002/ADR-004).

## 16. What happens during outages?

`evidence/failure_cases/outage_latest.json` — `local-balanced` fails ~100%
of requests for the middle 30% of a 900-request stream, then recovers:

| Segment | NR target share | NR success | Static target share | Static success |
|---|---|---|---|---|
| pre_outage | 28.3% | 99.0% | 56.2% | 97.8% |
| during_outage | 1.5% | 97.8% | 4.1% | 95.2% |
| post_recovery | 0.6% | 97.8% | 41.3% | 96.5% |

Both policies' traffic share to the outaged model collapses during the
outage — this is the shared circuit breaker (ADR-006), not something
specific to either policy. **The interesting, non-obvious result is
post-recovery**: `static_rule` bounces back to 41.3% share almost
immediately once the circuit closes, while NeuralRoute stays at 0.6% share.
This is because NeuralRoute's utility calculation blends the model's
*recent* (sliding-window) error rate into its failure-probability estimate
(`RoutingContext.failure_probability_for`), which stays elevated after
recovery, whereas `static_rule`'s selection logic doesn't
consider live health at all — it only loses eligibility while the circuit is
literally open. This is a genuine trade-off, not a bug: NeuralRoute is more
conservative (slower to fully trust a just-recovered model) at the cost of
being slower to route back to it.

The delay is long. The error window counts requests, not time, and only changes when
the model is called. Once NeuralRoute stops choosing the model, its old failures
stay in the window. Extending this stream by 3,000 healthy requests, the
model's share stayed at or below about 1% until roughly 2,400 requests after the outage ended
(`recovery` in [`supplementary_checks.json`](supplementary_checks.json)).

*Added on 2026-12-28.* An age limit on errors shortens this. With errors expiring after
300 simulated seconds, the model received 13% to 28% of traffic in the second block of 300
requests after the outage, against at most 1% without a limit. That holds over five seeds
([`recovery_with_expiry.json`](recovery_with_expiry.json)). After the outage, mean regret was
lower in all five, and no more requests failed during it. Mean quality was also lower, by
0.023 to 0.033, because traffic returned to the cheaper model. The API uses this limit. The
experiments in this report do not.

## 17. Limitations

- All results are against a **synthetic, seeded simulator**, not real
  proprietary models. Directionally plausible tier ordering does not mean
  the magnitudes generalize to real model behavior.
- **No LLM-judge or reference-answer quality scoring** is implemented; task
  quality is entirely the simulator's deterministic formula. A real
  deployment would need real quality measurement (§10 of the design brief),
  not shipped here.
- **Dataset-size scaling shows no clear benefit from more data** at the
  scales tested (§14) — this experiment's design (feature dimensionality,
  task complexity) likely saturates quickly; not a general claim that
  learned routing never benefits from scale.
- **Confidence threshold (`0.4`) and its std-scale constant (`0.18`) are
  hand-tuned**, not learned or swept, and no calibration curve (predicted
  confidence vs. empirical accuracy) has been produced — this would be
  needed before trusting the confidence value as a probability.
- **No online/contextual-bandit learning** is implemented — the router is
  trained offline and static at serving time; live health blending affects
  *eligibility/utility*, not the learned quality predictor itself. The
  architecture (ADR-001's shared `RoutingContext`) does not preclude adding
  this later.
- **In-memory-only state**: the API's decision log and health registry are
  process-local with no persistence; a restart clears all live health
  history (see `docs/operations/runbook.md`).
- **No authentication/rate-limiting** on the API (documented scope cut,
  ADR-009).
- **Single-machine load test only** (`evidence/load_tests/`), in-process
  ASGI transport, not a real network — throughput numbers characterize
  routing-decision CPU cost, not a production deployment's capacity.
