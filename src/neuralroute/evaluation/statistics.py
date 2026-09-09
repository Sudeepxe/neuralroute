"""Statistical evaluation utilities: bootstrap confidence intervals and
paired policy comparisons on the shared per-request evaluation frame.

Because `evaluate_policy` runs every policy over the *same* requests with the
*same* ground-truth outcomes, comparisons across policies are naturally
paired — we exploit that here rather than doing an unpaired test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class BootstrapCI:
    metric: str
    point_estimate: float
    ci_low: float
    ci_high: float
    n_resamples: int
    confidence_level: float


def bootstrap_ci(
    values: np.ndarray | pd.Series,
    metric_name: str,
    *,
    statistic=np.mean,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(values)
    point = float(statistic(values))
    if n < 2:
        return BootstrapCI(metric_name, point, point, point, n_resamples, confidence_level)

    resample_stats = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = values[rng.integers(0, n, size=n)]
        resample_stats[i] = statistic(sample)

    alpha = 1 - confidence_level
    lo, hi = np.percentile(resample_stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(metric_name, point, float(lo), float(hi), n_resamples, confidence_level)


@dataclass(frozen=True)
class PairedComparison:
    metric: str
    policy_a: str
    policy_b: str
    mean_diff: float  # mean(a) - mean(b)
    ci_low: float
    ci_high: float
    wilcoxon_statistic: float
    p_value: float
    effect_size_r: float
    n_pairs: int

    def interpretation(self, higher_is_better: bool = True) -> str:
        """`higher_is_better` must match the metric's semantics: True for
        quality, False for cost/latency/regret. Getting this wrong silently
        flips "favors X" to the opposite of what the numbers show — there is
        no way to infer it from the metric name alone, so callers must pass
        it explicitly (see benchmark.py for the mapping used in evidence)."""
        sig = (
            "statistically significant (p < 0.05)"
            if self.p_value < 0.05
            else "not statistically significant"
        )
        prefers_a = self.mean_diff > 0 if higher_is_better else self.mean_diff < 0
        direction = self.policy_a if prefers_a else self.policy_b
        return (
            f"{self.metric}: {self.policy_a} vs {self.policy_b}, mean diff={self.mean_diff:.4f} "
            f"95% CI=[{self.ci_low:.4f}, {self.ci_high:.4f}], {sig}, favors {direction} "
            f"(n={self.n_pairs}, effect size r={self.effect_size_r:.3f})"
        )


def paired_comparison(
    frame: pd.DataFrame,
    metric: str,
    policy_a: str,
    policy_b: str,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> PairedComparison:
    """Requires `frame` to contain both policies evaluated on identical
    `request_id`s (guaranteed by `evaluate_policy` being called on the same
    dataset split for every policy)."""

    a = frame[frame["policy_name"] == policy_a].set_index("request_id")[metric]
    b = frame[frame["policy_name"] == policy_b].set_index("request_id")[metric]
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    diffs = (a - b).to_numpy(dtype=np.float64)

    ci = bootstrap_ci(diffs, metric, n_resamples=n_resamples, seed=seed)

    if np.allclose(diffs, 0):
        wilcoxon_stat, p_value = 0.0, 1.0
    else:
        wilcoxon_stat, p_value = stats.wilcoxon(diffs)

    n = len(diffs)
    z = stats.norm.isf(p_value / 2) if 0 < p_value < 1 else 0.0
    effect_size_r = float(z / np.sqrt(n)) if n > 0 else 0.0

    return PairedComparison(
        metric=metric,
        policy_a=policy_a,
        policy_b=policy_b,
        mean_diff=float(diffs.mean()),
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        wilcoxon_statistic=float(wilcoxon_stat),
        p_value=float(p_value),
        effect_size_r=effect_size_r,
        n_pairs=n,
    )
