"""Pydantic request/response schemas for the NeuralRoute API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from neuralroute.simulation.types import TaskType


class RouteRequestBody(BaseModel):
    task_type: TaskType = TaskType.QA
    difficulty: float = Field(0.5, ge=0.0, le=1.0)
    length_tokens: int = Field(200, ge=0, le=200_000)
    requested_output_tokens: int = Field(180, ge=0, le=32_000)
    requires_structured_output: bool = False
    ambiguity: float = Field(0.2, ge=0.0, le=1.0)
    multi_step: bool = False
    num_instructions: int = Field(1, ge=0, le=200)
    domain: str = "general"
    max_cost_usd: float | None = None
    max_latency_s: float | None = None
    min_expected_quality: float | None = None
    max_retries: int = Field(
        2, ge=0, le=5, description="Extra attempts after a failed call. Used by /infer only."
    )
    deadline_s: float | None = Field(
        None, gt=0, description="Time limit for the whole call, retries included. /infer only."
    )


class CandidateScoreResponse(BaseModel):
    model_id: str
    eligible: bool
    exclusion_reason: str | None
    predicted_quality: float | None
    estimated_cost_usd: float | None
    estimated_latency_s: float | None
    utility: float | None


class RoutingDecisionResponse(BaseModel):
    request_id: str
    policy_name: str
    selected_model: str | None
    predicted_utility: float | None
    confidence: float | None
    candidates: list[CandidateScoreResponse]
    fallback_triggered: bool
    fallback_reason: str | None
    timestamp: str


class InferResponse(BaseModel):
    decision: RoutingDecisionResponse
    quality: float | None = None
    latency_s: float | None = None
    cost_usd: float | None = None
    success: bool
    failure_kind: str | None = Field(
        None, description="Why the call failed, for example `deadline_exceeded`."
    )


class ModelSummary(BaseModel):
    model_id: str
    tier: str
    error_rate: float
    p95_latency_s: float
    circuit_open: bool
