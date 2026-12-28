"""`/route`, `/infer`, `/routing/{id}` — the core request pipeline (section 14)."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from neuralroute.api.schemas import (
    CandidateScoreResponse,
    InferResponse,
    RouteRequestBody,
    RoutingDecisionResponse,
)
from neuralroute.config.routing_config import RoutingConstraints, UtilityWeights
from neuralroute.inference.errors import ProviderError
from neuralroute.observability.logging import get_logger
from neuralroute.observability.metrics import (
    CONSTRAINT_VIOLATIONS_TOTAL,
    MODEL_LATENCY_SECONDS,
    MODEL_REQUESTS_TOTAL,
    ROUTING_CONFIDENCE,
    ROUTING_DECISIONS_TOTAL,
    ROUTING_OVERHEAD_SECONDS,
)
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.decision import RoutingDecision
from neuralroute.security.validation import ValidationError, validate_request_bounds
from neuralroute.simulation.types import SimulatedRequest

router = APIRouter(tags=["routing"])
logger = get_logger(__name__)


def _to_simulated_request(request_id: str, body: RouteRequestBody) -> SimulatedRequest:
    return SimulatedRequest(
        request_id=request_id,
        task_type=body.task_type,
        difficulty=body.difficulty,
        length_tokens=body.length_tokens,
        requires_structured_output=body.requires_structured_output,
        ambiguity=body.ambiguity,
        multi_step=body.multi_step,
        num_instructions=body.num_instructions,
        requested_output_tokens=body.requested_output_tokens,
        domain=body.domain,
    )


def _decision_to_response(decision: RoutingDecision) -> RoutingDecisionResponse:
    return RoutingDecisionResponse(
        request_id=decision.request_id,
        policy_name=decision.policy_name,
        selected_model=decision.selected_model,
        predicted_utility=decision.predicted_utility,
        confidence=decision.confidence,
        candidates=[
            CandidateScoreResponse(
                model_id=c.model_id,
                eligible=c.eligible,
                exclusion_reason=c.exclusion_reason,
                predicted_quality=c.predicted_quality,
                estimated_cost_usd=c.estimated_cost_usd,
                estimated_latency_s=c.estimated_latency_s,
                utility=c.utility,
            )
            for c in decision.candidates
        ],
        fallback_triggered=decision.fallback_triggered,
        fallback_reason=decision.fallback_reason,
        timestamp=decision.timestamp,
    )


def _make_decision(request: Request, body: RouteRequestBody) -> RoutingDecision:
    state = request.app.state.neuralroute
    try:
        validate_request_bounds(
            length_tokens=body.length_tokens,
            requested_output_tokens=body.requested_output_tokens,
            num_instructions=body.num_instructions,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    request_id = state.new_request_id()
    sim_request = _to_simulated_request(request_id, body)
    constraints = RoutingConstraints(
        max_cost_usd=body.max_cost_usd,
        max_latency_s=body.max_latency_s,
        min_expected_quality=body.min_expected_quality,
        max_retries=body.max_retries,
        deadline_s=body.deadline_s,
    )
    health = state.health_registry.snapshot_all()
    context = RoutingContext(
        candidates=tuple(state.profiles.values()),
        constraints=constraints,
        utility_weights=UtilityWeights(),
        health=health,
    )

    start = time.monotonic()
    decision = state.policy.decide(sim_request, context)
    ROUTING_OVERHEAD_SECONDS.observe(time.monotonic() - start)

    ROUTING_DECISIONS_TOTAL.labels(
        policy=decision.policy_name,
        selected_model=decision.selected_model or "none",
        fallback=str(decision.fallback_triggered),
    ).inc()
    if decision.confidence is not None:
        ROUTING_CONFIDENCE.labels(policy=decision.policy_name).observe(decision.confidence)
    if decision.selected_model is None:
        CONSTRAINT_VIOLATIONS_TOTAL.labels(reason=decision.fallback_reason or "unknown").inc()

    state.record_decision(decision)
    logger.info(
        "routing_decision",
        request_id=request_id,
        selected_model=decision.selected_model,
        confidence=decision.confidence,
        fallback=decision.fallback_triggered,
    )
    return decision


@router.post("/route", response_model=RoutingDecisionResponse)
async def route(body: RouteRequestBody, request: Request) -> RoutingDecisionResponse:
    decision = _make_decision(request, body)
    return _decision_to_response(decision)


@router.post("/infer", response_model=InferResponse)
async def infer(body: RouteRequestBody, request: Request) -> InferResponse:
    state = request.app.state.neuralroute
    decision = _make_decision(request, body)

    if decision.selected_model is None:
        return InferResponse(decision=_decision_to_response(decision), success=False)

    client = state.clients[decision.selected_model]
    try:
        outcome = await client.execute(
            _to_simulated_request(decision.request_id, body),
            max_retries=body.max_retries,
            deadline_s=body.deadline_s,
        )
    except ProviderError as exc:
        MODEL_REQUESTS_TOTAL.labels(model_id=decision.selected_model, outcome=exc.kind.value).inc()
        return InferResponse(
            decision=_decision_to_response(decision), success=False, failure_kind=exc.kind.value
        )

    MODEL_REQUESTS_TOTAL.labels(model_id=decision.selected_model, outcome="success").inc()
    MODEL_LATENCY_SECONDS.labels(model_id=decision.selected_model).observe(outcome.latency_s)
    return InferResponse(
        decision=_decision_to_response(decision),
        quality=outcome.quality,
        latency_s=outcome.latency_s,
        cost_usd=outcome.cost_usd,
        success=True,
    )


@router.get("/routing/{request_id}", response_model=RoutingDecisionResponse)
async def get_routing_decision(request_id: str, request: Request) -> RoutingDecisionResponse:
    state = request.app.state.neuralroute
    decision = state.get_decision(request_id)
    if decision is None:
        raise HTTPException(status_code=404, detail=f"no routing decision found for '{request_id}'")
    return _decision_to_response(decision)
