from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import platform
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch
import yaml

from .config import ExperimentConfig
from .utils import stable_hash, write_json


class ExperimentRegistry:
    def __init__(self, config: ExperimentConfig):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fingerprint = stable_hash(config.to_dict(), length=8)
        self.run_id = f"{config.experiment_name}-{timestamp}-{fingerprint}"
        self.path = Path(config.output_dir) / self.run_id
        self.checkpoint_dir = self.path / "checkpoints"
        self.path.mkdir(parents=True, exist_ok=False)
        self.checkpoint_dir.mkdir()
        (self.path / "config.yaml").write_text(
            yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8"
        )
        write_json(
            self.path / "manifest.json",
            {
                "run_id": self.run_id,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "config_hash": fingerprint,
                "status": "running",
                "scope_note": "Computational circuit model; not diagnostic or medical guidance.",
                "evidence_sources": [
                    "10.3390/diagnostics15040434",
                    "10.3390/brainsci14121196",
                ],
            },
        )
        packages = {}
        for package in ["torch", "numpy", "pandas", "scipy", "scikit-learn"]:
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = "not-installed"
        write_json(
            self.path / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": packages,
            },
        )

    def save_checkpoint(
        self, seed: int, model, metadata: dict[str, Any], label: str = "healthy"
    ) -> Path:
        path = self.checkpoint_dir / f"{label}_seed_{seed}.pt"
        torch.save({"model_state": model.state_dict(), "metadata": metadata}, path)
        return path

    def write_history(self, rows: list[dict[str, Any]]) -> None:
        pd.DataFrame(rows).to_csv(self.path / "training_history.csv", index=False)

    def write_metrics(self, rows: list[dict[str, Any]]) -> None:
        pd.DataFrame(rows).to_csv(self.path / "metrics.csv", index=False)

    def write_analysis(self, name: str, frame: pd.DataFrame) -> None:
        frame.to_csv(self.path / f"{name}.csv", index=False)

    def fail(self, error: Exception) -> None:
        import json

        manifest_path = self.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update({"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        write_json(manifest_path, manifest)

    def finalize(self, summary: dict[str, Any]) -> None:
        manifest_path = self.path / "manifest.json"
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = {}
        for artifact in sorted(self.path.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
                artifacts[str(artifact.relative_to(self.path)).replace("\\", "/")] = {
                    "sha256": digest,
                    "bytes": artifact.stat().st_size,
                }
        manifest.update({"status": "complete", "summary": summary, "artifacts": artifacts})
        write_json(manifest_path, manifest)
