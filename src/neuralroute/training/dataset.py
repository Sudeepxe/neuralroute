"""Builds the routing training dataset from the deterministic simulator.

Every row is (request features, candidate model, observed outcome). This is
the ONLY source of "ground truth" quality/cost/latency used anywhere in
NeuralRoute — training, evaluation, and the Oracle baseline all read from
data produced here (see section 9/10/11).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

import pandas as pd

from neuralroute.features.extractor import FeatureExtractor
from neuralroute.features.schema import FEATURE_NAMES
from neuralroute.simulation.model_profiles import ModelProfile
from neuralroute.simulation.outcome import run_outcome
from neuralroute.simulation.types import SimulatedRequest
from neuralroute.simulation.workload import WorkloadConfig, generate_requests

_extractor = FeatureExtractor()


def dataset_version_hash(
    workload: WorkloadConfig, n_requests: int, seed: int, model_ids: list[str]
) -> str:
    payload = {
        "workload_name": workload.name,
        "task_weights": {k.value: v for k, v in workload.task_weights.items()},
        "difficulty_mean": workload.difficulty_mean,
        "difficulty_std": workload.difficulty_std,
        "length_mean_tokens": workload.length_mean_tokens,
        "n_requests": n_requests,
        "seed": seed,
        "model_ids": sorted(model_ids),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class RoutingDataset:
    version: str
    workload_name: str
    seed: int
    frame: pd.DataFrame
    requests: dict[str, SimulatedRequest]


def build_dataset(
    workload: WorkloadConfig,
    n_requests: int,
    seed: int,
    profiles: dict[str, ModelProfile],
    *,
    failure_multiplier: float = 1.0,
    latency_multiplier: float = 1.0,
    quality_shift: float = 0.0,
) -> RoutingDataset:
    requests = generate_requests(workload, n_requests, seed)
    model_ids = sorted(profiles.keys())
    version = dataset_version_hash(workload, n_requests, seed, model_ids)

    rows: list[dict] = []
    for req in requests:
        feats = _extractor.extract(req)
        for model_id in model_ids:
            profile = profiles[model_id]
            rng = random.Random(f"{seed}:{req.request_id}:{model_id}")
            outcome = run_outcome(
                profile,
                req,
                rng,
                failure_multiplier=failure_multiplier,
                latency_multiplier=latency_multiplier,
                quality_shift=quality_shift,
            )
            row: dict[str, object] = dict(feats)
            row.update(
                request_id=req.request_id,
                task_type=req.task_type.value,
                model_id=model_id,
                quality=outcome.quality,
                cost_usd=outcome.cost_usd,
                latency_s=outcome.latency_s,
                success=outcome.success,
                failure_reason=outcome.failure_reason,
            )
            rows.append(row)

    frame = pd.DataFrame(rows)
    ordered_cols = list(FEATURE_NAMES) + [
        "request_id",
        "task_type",
        "model_id",
        "quality",
        "cost_usd",
        "latency_s",
        "success",
        "failure_reason",
    ]
    frame = frame[ordered_cols]
    return RoutingDataset(
        version=version,
        workload_name=workload.name,
        seed=seed,
        frame=frame,
        requests={r.request_id: r for r in requests},
    )
