"""Controlled load test against the NeuralRoute API (in-process ASGI, no
network) at low/medium/high concurrency. Writes real measured results to
evidence/load_tests/ — never fabricated.

Usage: .venv/bin/python scripts/load_test.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

import httpx

from neuralroute.api.app import create_app

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_LEVELS = {"low": 5, "medium": 25, "high": 100}
_REQUESTS_PER_LEVEL = 300


async def _fire_one(client: httpx.AsyncClient) -> tuple[float, bool]:
    start = time.monotonic()
    try:
        r = await client.post("/route", json={"task_type": "qa", "difficulty": 0.4})
        ok = r.status_code == 200
    except Exception:
        ok = False
    return time.monotonic() - start, ok


async def _run_level(client: httpx.AsyncClient, concurrency: int, n_requests: int) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def bound():
        async with sem:
            return await _fire_one(client)

    start = time.monotonic()
    results = await asyncio.gather(*(bound() for _ in range(n_requests)))
    wall_s = time.monotonic() - start

    latencies = sorted(r[0] for r in results)
    errors = sum(1 for r in results if not r[1])

    def pct(p):
        idx = min(len(latencies) - 1, int(p * (len(latencies) - 1)))
        return latencies[idx]

    return {
        "concurrency": concurrency,
        "n_requests": n_requests,
        "wall_s": wall_s,
        "throughput_rps": n_requests / wall_s if wall_s > 0 else None,
        "p50_latency_s": pct(0.50),
        "p95_latency_s": pct(0.95),
        "p99_latency_s": pct(0.99),
        "error_rate": errors / n_requests,
    }


async def main() -> dict:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    results = {}
    # Trigger the FastAPI lifespan (model load/training) once up front.
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        app.router.lifespan_context(app),
    ):
        for level, concurrency in _LEVELS.items():
            results[level] = await _run_level(client, concurrency, _REQUESTS_PER_LEVEL)
    return results


if __name__ == "__main__":
    output = asyncio.run(main())
    print(json.dumps(output, indent=2))
    out_path = Path("evidence/load_tests/load_test_latest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
