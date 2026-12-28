"""First-class experiment runner: every experiment records enough metadata to
be reproduced (section 30/31) and writes a structured JSON artifact.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _git_dirty() -> bool | None:
    """Whether tracked source files differ from the recorded commit. Files in
    `evidence/` are left out, because experiments themselves rewrite them."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!evidence"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _dependency_snapshot() -> dict[str, str]:
    try:
        import importlib.metadata as im

        names = ["scikit-learn", "numpy", "pandas", "scipy", "fastapi", "pydantic"]
        return {n: im.version(n) for n in names if _dist_exists(n)}
    except Exception:
        return {}


def _dist_exists(name: str) -> bool:
    try:
        import importlib.metadata as im

        im.version(name)
        return True
    except Exception:
        return False


@dataclass
class ExperimentMetadata:
    experiment_id: str
    experiment_name: str
    timestamp: str
    git_commit: str | None
    seed: int
    python_version: str
    platform: str
    dependency_versions: dict[str, str]
    config: dict[str, Any]
    runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    metadata: ExperimentMetadata
    metrics: dict[str, Any]

    def to_dict(self) -> dict:
        return {"metadata": asdict(self.metadata), "metrics": self.metrics}


class ExperimentEngine:
    def __init__(self, evidence_dir: str | Path = "evidence"):
        self.evidence_dir = Path(evidence_dir)

    def run(
        self,
        name: str,
        category: str,
        seed: int,
        config: dict[str, Any],
        fn,
    ) -> ExperimentResult:
        """`fn(seed) -> dict` performs the actual experiment and returns a
        JSON-serializable metrics dict."""
        start = time.monotonic()
        metrics = fn(seed)
        runtime = time.monotonic() - start

        metadata = ExperimentMetadata(
            experiment_id=str(uuid.uuid4()),
            experiment_name=name,
            timestamp=datetime.now(UTC).isoformat(),
            git_commit=_git_commit(),
            seed=seed,
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            dependency_versions=_dependency_snapshot(),
            config=config,
            runtime_s=runtime,
            extra={"git_dirty": _git_dirty()},
        )
        result = ExperimentResult(metadata=metadata, metrics=metrics)
        self._save(category, name, result)
        return result

    def _save(self, category: str, name: str, result: ExperimentResult) -> None:
        out_dir = self.evidence_dir / category
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = result.metadata.timestamp.replace("+00:00", "Z").replace(":", "")
        path = out_dir / f"{name}_{stamp}.json"
        path.write_text(json.dumps(result.to_dict(), indent=2, default=str))
        latest = out_dir / f"{name}_latest.json"
        latest.write_text(json.dumps(result.to_dict(), indent=2, default=str))

    def list_results(self, category: str) -> list[Path]:
        out_dir = self.evidence_dir / category
        if not out_dir.exists():
            return []
        return sorted(out_dir.glob("*_latest.json"))
