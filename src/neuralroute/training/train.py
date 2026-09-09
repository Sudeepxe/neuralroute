"""Trains a `RouterModel` from a routing dataset split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuralroute.features.schema import FEATURE_NAMES
from neuralroute.models.router_model import RouterModel


def train_router_model(
    train_frame: pd.DataFrame,
    dataset_version: str,
    *,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int | None = 8,
) -> RouterModel:
    features_by_model: dict[str, np.ndarray] = {}
    targets_by_model: dict[str, np.ndarray] = {}

    for model_id, group in train_frame.groupby("model_id"):
        features_by_model[model_id] = group[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
        targets_by_model[model_id] = group["quality"].to_numpy(dtype=np.float64)

    model = RouterModel(random_state=random_state, n_estimators=n_estimators, max_depth=max_depth)
    model.fit(features_by_model, targets_by_model, dataset_version=dataset_version)
    return model
