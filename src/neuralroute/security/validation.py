"""Input validation / resource-exhaustion guards for API-facing requests.

These bounds exist specifically against the threat model in
docs/security/threat-model.md: a malicious or buggy client requesting
unbounded output size, absurd instruction counts, or an unbounded number of
requested candidate models could otherwise drive unbounded cost/latency/
memory in the routing and simulation layers.
"""

from __future__ import annotations

MAX_LENGTH_TOKENS = 200_000
MAX_REQUESTED_OUTPUT_TOKENS = 32_000
MAX_NUM_INSTRUCTIONS = 200
MAX_CANDIDATE_MODELS = 32


class ValidationError(ValueError):
    pass


def validate_request_bounds(
    *,
    length_tokens: int,
    requested_output_tokens: int,
    num_instructions: int,
) -> None:
    if not (0 <= length_tokens <= MAX_LENGTH_TOKENS):
        raise ValidationError(f"length_tokens out of bounds: {length_tokens}")
    if not (0 <= requested_output_tokens <= MAX_REQUESTED_OUTPUT_TOKENS):
        raise ValidationError(f"requested_output_tokens out of bounds: {requested_output_tokens}")
    if not (0 <= num_instructions <= MAX_NUM_INSTRUCTIONS):
        raise ValidationError(f"num_instructions out of bounds: {num_instructions}")


def validate_candidate_count(n: int) -> None:
    if n > MAX_CANDIDATE_MODELS:
        raise ValidationError(f"too many candidate models: {n} > {MAX_CANDIDATE_MODELS}")
