from __future__ import annotations

import numpy as np

from neuralroute.features.schema import FEATURE_NAMES
from neuralroute.models.router_model import RouterModel


def test_prediction_equals_scikit_learns_own(small_model, small_split):
    """`predict` reads the fitted trees directly for speed. It must give
    exactly what scikit-learn's public method gives."""
    rows = small_split.test[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    for model_id in small_model.known_model_ids:
        trees = small_model._estimators[model_id].estimators_
        for x in rows[:30]:
            votes = np.array([tree.predict(x.reshape(1, -1))[0] for tree in trees])
            prediction = small_model.predict(model_id, x)
            assert prediction.mean == float(np.clip(votes.mean(), 0.0, 1.0))
            assert prediction.std == float(votes.std())


def test_saved_model_predicts_the_same(small_model, tmp_path):
    small_model.save(tmp_path)
    loaded = RouterModel.load(tmp_path)
    x = np.full(len(FEATURE_NAMES), 0.5)
    for model_id in small_model.known_model_ids:
        assert loaded.predict(model_id, x) == small_model.predict(model_id, x)
    assert loaded.metadata == small_model.metadata
