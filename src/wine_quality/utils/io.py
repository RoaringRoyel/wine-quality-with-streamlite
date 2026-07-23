"""Small shared IO helpers, typed and centralized in one place."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import yaml

from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger

logger = get_logger(__name__)


def read_yaml(path: Path) -> dict:
    """Load a YAML file into a dict."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = yaml.safe_load(f)
        logger.info("Loaded YAML file: %s", path)
        return content or {}
    except Exception as e:
        raise CustomException(e, sys) from e


def create_directories(paths: list[Path | str], verbose: bool = True) -> None:
    """Create each directory in ``paths`` (including parents) if missing."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
        if verbose:
            logger.info("Ensured directory exists: %s", path)


def save_json(path: Path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Saved JSON file: %s", path)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_object(obj: Any, path: Path) -> None:
    """Serialize any picklable object (e.g. a fitted model) with joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved binary object: %s", path)


def load_object(path: Path) -> Any:
    return joblib.load(path)


def get_size_kb(path: Path) -> str:
    size_kb = round(Path(path).stat().st_size / 1024)
    return f"~ {size_kb} KB"
