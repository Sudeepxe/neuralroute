"""Prometheus-compatible metrics for the routing/inference pipeline."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

ROUTING_DECISIONS_TOTAL = Counter(
    "neuralroute_routing_decisions_total",
    "Routing decisions made",
    ["policy", "selected_model", "fallback"],
)

ROUTING_CONFIDENCE = Histogram(
    "neuralroute_routing_confidence",
    "Confidence of routing decisions",
    ["policy"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

MODEL_REQUESTS_TOTAL = Counter(
    "neuralroute_model_requests_total",
    "Requests sent to a candidate model",
    ["model_id", "outcome"],
)

MODEL_LATENCY_SECONDS = Histogram(
    "neuralroute_model_latency_seconds",
    "Observed candidate model latency",
    ["model_id"],
)

ROUTING_OVERHEAD_SECONDS = Histogram(
    "neuralroute_routing_overhead_seconds",
    "Time spent in the routing decision pipeline, excluding model execution",
)

CONSTRAINT_VIOLATIONS_TOTAL = Counter(
    "neuralroute_constraint_violations_total",
    "Requests for which no eligible candidate satisfied constraints",
    ["reason"],
)
