"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from neuralroute.api.routes import health, metrics, models, routing
from neuralroute.api.state import AppState
from neuralroute.config.settings import get_settings
from neuralroute.observability.logging import configure_logging, get_logger

logger = get_logger(__name__)

_DEFAULT_MODEL_DIR = "experiments/models/latest"


def _load_or_train_model(seed: int):
    from neuralroute.models.router_model import RouterModel
    from neuralroute.simulation.model_profiles import default_profiles
    from neuralroute.simulation.workload import default_workload
    from neuralroute.training.dataset import build_dataset
    from neuralroute.training.split import split_dataset
    from neuralroute.training.train import train_router_model

    model_dir = Path(_DEFAULT_MODEL_DIR)
    if (model_dir / "metadata.json").exists():
        logger.info("loading_router_model", path=str(model_dir))
        return RouterModel.load(model_dir)

    logger.warning(
        "no_trained_model_found_training_fallback",
        hint="run `neuralroute train` to persist a model at " + _DEFAULT_MODEL_DIR,
    )
    profiles = default_profiles()
    dataset = build_dataset(default_workload(), n_requests=1500, seed=seed, profiles=profiles)
    split = split_dataset(dataset.frame, seed=seed)
    return train_router_model(split.train, dataset.version, random_state=seed)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    model = _load_or_train_model(settings.random_seed)
    app.state.neuralroute = AppState(
        model, seed=settings.random_seed, health_max_age_s=settings.health_max_age_seconds
    )
    logger.info("neuralroute_api_started", model_ids=app.state.neuralroute.model.known_model_ids)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="NeuralRoute API",
        description="Learning-based multi-model inference routing.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(routing.router)
    app.include_router(models.router)
    app.include_router(metrics.router)
    return app


app = create_app()
