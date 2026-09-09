"""Privacy helpers: NeuralRoute never persists raw request text.

`SimulatedRequest` (see neuralroute.simulation.types) already models requests
as structural attributes rather than free text, but any future adapter that
accepts real text must run it through `content_hash` before it touches a log
line, trace span, or stored artifact.
"""

from __future__ import annotations

import hashlib


def content_hash(text: str) -> str:
    """One-way, non-reversible identifier for otherwise-unlogged content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def redact(text: str, keep_chars: int = 0) -> str:
    """Returns a redacted placeholder; `keep_chars` optionally preserves a
    short, non-identifying prefix for debugging (default: none)."""
    prefix = text[:keep_chars] if keep_chars else ""
    return f"{prefix}<redacted:{len(text)}chars:{content_hash(text)}>"
