"""Load project configurations and directory paths from configs/config.yaml."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    """Load primary project configuration with environment override support."""
    with open(CONFIG_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("FRAUD_FAST") == "1":
        cfg["runtime"]["fast"] = True
    return cfg


def load_features_config() -> dict:
    """Retrieve feature-engineering domain rules (entity keys, email mappings, device rules)."""
    return load_config().get("features", {})


def load_model_config() -> dict:
    """Retrieve model training hyperparameters and tuning search space."""
    return load_config().get("models", {})


def project_path(*parts: str) -> Path:
    """Resolve an absolute path anchored at the project repository root."""
    return ROOT.joinpath(*parts)
