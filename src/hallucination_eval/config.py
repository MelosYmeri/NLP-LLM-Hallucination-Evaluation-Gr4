"""Loading of the central experiment configuration (config.yaml)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

# src/hallucination_eval/config.py -> repository root is two levels above the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Read config.yaml and return it as a dictionary.

    Relative paths in the ``paths`` section are resolved against the repository
    root, so notebooks work no matter which folder they are started from.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    resolved = {}
    for key, value in config.get("paths", {}).items():
        resolved[key] = (REPO_ROOT / value).resolve()
    config["paths"] = resolved
    return config


def ensure_dirs(config: Dict[str, Any]) -> None:
    """Create every folder listed in the ``paths`` section if it does not exist."""
    for path in config["paths"].values():
        Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    """Fix random seeds so sampling and generation are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for the data and metric steps
        pass
