"""Configuration helpers for FedSkin-Open."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    return config


def ensure_output_dirs(config: dict[str, Any]) -> None:
    """Create configured output directories if they do not exist."""

    outputs = config.get("outputs", {})
    for key in ("run_dir", "metrics_dir", "plots_dir", "checkpoints_dir"):
        value = outputs.get(key)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)


__all__ = ["ensure_output_dirs", "load_config"]
