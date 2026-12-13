"""Portable path resolution and runtime configuration for EWIDS-16."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_VAULT_SHA256 = "E50E5B4DD91B80809E92F59835E9E4881E0315EBE88461A78F824FA8609871E3"
PURGE_GAP_WINDOWS = 60  # 60 x 250 ms = 15.0 s chronological embargo per trace


def default_repo_root() -> Path:
    """Resolve the repository root dynamically from this module's location."""
    return Path(__file__).resolve().parents[2]


def new_results_dir(prefix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return default_repo_root() / "results" / "runs" / f"{prefix}-{stamp}"


@dataclass(frozen=True)
class EwidsPaths:
    """Zero-hardcode filesystem layout resolved from CLI flags, env vars, or repo root."""

    repo_root: Path
    data_dir: Path
    results_dir: Path
    logs_dir: Path
    artifacts_dir: Path
    figures_dir: Path
    weights_header: Path
    test_vectors_header: Path

    @classmethod
    def resolve(
        cls,
        data_dir: Path | None = None,
        results_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        figures_dir: Path | None = None,
    ) -> EwidsPaths:
        root = default_repo_root()
        env_data = os.environ.get("EWIDS_DATA_DIR")
        resolved_data = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else (
                Path(env_data).expanduser().resolve()
                if env_data
                else (root / "data" / "derived").resolve()
            )
        )
        resolved_results = (
            Path(results_dir).expanduser().resolve()
            if results_dir is not None
            else (root / "results").resolve()
        )
        resolved_artifacts = (
            Path(artifacts_dir).expanduser().resolve()
            if artifacts_dir is not None
            else (root / "artifacts" / "models").resolve()
        )
        resolved_figures = (
            Path(figures_dir).expanduser().resolve()
            if figures_dir is not None
            else (root / "figures").resolve()
        )
        return cls(
            repo_root=root,
            data_dir=resolved_data,
            results_dir=resolved_results,
            logs_dir=resolved_results / "logs",
            artifacts_dir=resolved_artifacts,
            figures_dir=resolved_figures,
            weights_header=root / "firmware" / "components" / "ewids_core" / "include" / "ewids_model_weights.h",
            test_vectors_header=root / "firmware" / "tests" / "test_vectors.h",
        )

    def ensure_output_dirs(self) -> None:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.weights_header.parent.mkdir(parents=True, exist_ok=True)
        self.test_vectors_header.parent.mkdir(parents=True, exist_ok=True)
