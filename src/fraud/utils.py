"""Small helpers shared across the project."""

import json
import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Make random choices repeatable."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str = "fraud") -> logging.Logger:
    """A logger that prints time and message, created once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def _to_builtin(value):
    """Turn numpy numbers into plain Python numbers so they can be written as JSON."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot write {type(value)} to JSON")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    """Print how long a block of code took."""
    start = time.time()
    yield
    message = f"{label}: {time.time() - start:.1f}s"
    (logger.info if logger else print)(message)
