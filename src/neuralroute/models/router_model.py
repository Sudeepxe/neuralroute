"""The learned NeuralRoute quality model.

Design (ADR-002): one `RandomForestRegressor` per candidate model, predicting
expected task quality from request features. Random forests are used
specifically because per-tree predictions give a principled, cheap
uncertainty estimate (the std across trees) without a second model — this
becomes the router's confidence signal (ADR-005). Utility (quality vs. cost
vs. latency vs. failure risk) is computed downstream in
`neuralroute.routing.utility`; this model answers only the quality question.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from neuralroute.features.schema import FEATURE_VERSION

MODEL_VERSION = "v1"


@dataclass
class RouterModelMetadata:
    model_version: str
    feature_version: str
    dataset_version: str
    trained_at: str
    model_ids: list[str]
    n_estimators: int
    max_depth: int | None
    random_state: int
    train_rows: int

    def to_dict(self) -> dict:
        return {
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "dataset_version": self.dataset_version,
            "trained_at": self.trained_at,
            "model_ids": self.model_ids,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "random_state": self.random_state,
            "train_rows": self.train_rows,
        }


@dataclass
class QualityPrediction:
    mean: float
    std: float


class RouterModel:
    """One RandomForestRegressor per candidate model id."""

    def __init__(self, random_state: int = 42, n_estimators: int = 200, max_depth: int | None = 8):
        self._random_state = random_state
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._estimators: dict[str, RandomForestRegressor] = {}
        self.metadata: RouterModelMetadata | None = None

    def fit(
        self,
        features_by_model: dict[str, np.ndarray],
        targets_by_model: dict[str, np.ndarray],
        dataset_version: str,
    ) -> None:
        model_ids = sorted(features_by_model.keys())
        total_rows = 0
        for model_id in model_ids:
            X = features_by_model[model_id]
            y = targets_by_model[model_id]
            total_rows += len(y)
            forest = RandomForestRegressor(
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                random_state=self._random_state,
                n_jobs=-1,
            )
            forest.fit(X, y)
            self._estimators[model_id] = forest

        self.metadata = RouterModelMetadata(
            model_version=MODEL_VERSION,
            feature_version=FEATURE_VERSION,
            dataset_version=dataset_version,
            trained_at=datetime.now(UTC).isoformat(),
            model_ids=model_ids,
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            random_state=self._random_state,
            train_rows=total_rows,
        )

    def predict(self, model_id: str, x: np.ndarray) -> QualityPrediction:
        """`x` is a single feature row of shape (n_features,)."""
        forest = self._estimators[model_id]
        # `tree.predict` spends nearly all its time validating a single row.
        # Asking the fitted tree directly returns the same number: scikit-learn
        # also converts the input to float32 first.
        x2d = x.reshape(1, -1).astype(np.float32)
        per_tree = np.array([tree.tree_.predict(x2d).item() for tree in forest.estimators_])
        mean = float(np.clip(per_tree.mean(), 0.0, 1.0))
        std = float(per_tree.std())
        return QualityPrediction(mean=mean, std=std)

    @property
    def known_model_ids(self) -> list[str]:
        return list(self._estimators.keys())

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._estimators, directory / "estimators.joblib")
        assert self.metadata is not None
        (directory / "metadata.json").write_text(json.dumps(self.metadata.to_dict(), indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> RouterModel:
        directory = Path(directory)
        estimators = joblib.load(directory / "estimators.joblib")
        meta_dict = json.loads((directory / "metadata.json").read_text())
        instance = cls(
            random_state=meta_dict["random_state"],
            n_estimators=meta_dict["n_estimators"],
            max_depth=meta_dict["max_depth"],
        )
        instance._estimators = estimators
        instance.metadata = RouterModelMetadata(**meta_dict)
        return instance
