from __future__ import annotations

import pytest

from neuralroute.simulation.model_profiles import default_profiles
from neuralroute.simulation.workload import default_workload
from neuralroute.training.dataset import build_dataset
from neuralroute.training.split import split_dataset
from neuralroute.training.train import train_router_model


@pytest.fixture(scope="session")
def profiles():
    return default_profiles()


@pytest.fixture(scope="session")
def small_dataset(profiles):
    return build_dataset(default_workload(), n_requests=250, seed=7, profiles=profiles)


@pytest.fixture(scope="session")
def small_split(small_dataset):
    return split_dataset(small_dataset.frame, seed=7)


@pytest.fixture(scope="session")
def small_model(small_split, small_dataset):
    return train_router_model(
        small_split.train, small_dataset.version, random_state=7, n_estimators=30
    )
