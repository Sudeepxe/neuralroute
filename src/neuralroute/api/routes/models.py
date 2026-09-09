from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from neuralroute.api.schemas import ModelSummary

router = APIRouter(tags=["models"])


@router.get("/models", response_model=list[ModelSummary])
async def list_models(request: Request) -> list[ModelSummary]:
    state = request.app.state.neuralroute
    summaries = []
    for model_id, profile in state.profiles.items():
        snap = state.health_registry.get(model_id).snapshot()
        summaries.append(
            ModelSummary(
                model_id=model_id,
                tier=profile.tier,
                error_rate=snap.error_rate,
                p95_latency_s=snap.p95_latency_s,
                circuit_open=snap.is_open,
            )
        )
    return summaries


@router.get("/models/{model_id}", response_model=ModelSummary)
async def get_model(model_id: str, request: Request) -> ModelSummary:
    state = request.app.state.neuralroute
    if model_id not in state.profiles:
        raise HTTPException(status_code=404, detail=f"unknown model_id '{model_id}'")
    profile = state.profiles[model_id]
    snap = state.health_registry.get(model_id).snapshot()
    return ModelSummary(
        model_id=model_id,
        tier=profile.tier,
        error_rate=snap.error_rate,
        p95_latency_s=snap.p95_latency_s,
        circuit_open=snap.is_open,
    )
