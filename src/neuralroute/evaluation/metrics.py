"""Aggregate metrics computed from an evaluation-harness result frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PolicyMetrics:
    policy_name: str
    n_requests: int
    mean_quality: float
    success_rate: float
    mean_cost_usd: float
    total_cost_usd: float
    cost_per_success_usd: float
    p50_latency_s: float
    p95_latency_s: float
    p99_latency_s: float
    fallback_rate: float
    failure_rate: float
    mean_regret: float
    median_regret: float
    p95_regret: float
    mean_oracle_gap: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def compute_policy_metrics(frame: pd.DataFrame, policy_name: str) -> PolicyMetrics:
    df = frame[frame["policy_name"] == policy_name]
    n = len(df)
    if n == 0:
        raise ValueError(f"no evaluation rows for policy '{policy_name}'")

    successes = df["success"].sum()
    cost_per_success = df["cost_usd"].sum() / successes if successes > 0 else float("nan")
    oracle_gap = (df["oracle_utility"] - df["utility"]).mean()

    return PolicyMetrics(
        policy_name=policy_name,
        n_requests=n,
        mean_quality=float(df["quality"].mean()),
        success_rate=float(df["success"].mean()),
        mean_cost_usd=float(df["cost_usd"].mean()),
        total_cost_usd=float(df["cost_usd"].sum()),
        cost_per_success_usd=float(cost_per_success),
        p50_latency_s=float(np.percentile(df["latency_s"], 50)),
        p95_latency_s=float(np.percentile(df["latency_s"], 95)),
        p99_latency_s=float(np.percentile(df["latency_s"], 99)),
        fallback_rate=float(df["fallback_triggered"].mean()),
        failure_rate=float((~df["success"]).mean()),
        mean_regret=float(df["regret"].mean()),
        median_regret=float(df["regret"].median()),
        p95_regret=float(np.percentile(df["regret"], 95)),
        mean_oracle_gap=float(oracle_gap),
    )


def compute_all_policy_metrics(frame: pd.DataFrame) -> list[PolicyMetrics]:
    return [compute_policy_metrics(frame, p) for p in sorted(frame["policy_name"].unique())]


def metrics_by_difficulty_bucket(frame: pd.DataFrame, policy_name: str) -> pd.DataFrame:
    df = frame[frame["policy_name"] == policy_name].copy()
    df["difficulty_bucket"] = pd.cut(
        df["difficulty"], bins=[-0.01, 0.33, 0.66, 1.01], labels=["easy", "medium", "hard"]
    )
    return (
        df.groupby("difficulty_bucket", observed=True)
        .agg(
            n=("request_id", "count"),
            mean_quality=("quality", "mean"),
            mean_regret=("regret", "mean"),
            success_rate=("success", "mean"),
        )
        .reset_index()
    )
