"""Loader: persist processed data and artefacts safely (with logging)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .utils import save_json as _save_json

logger = logging.getLogger(__name__)


def save_dataframe(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a DataFrame to CSV, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 with BOM lets Excel on Windows detect Vietnamese text correctly.
    df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Saved %s  shape=%s", path, df.shape)
    return path


def save_json(obj: dict, output_path: str | Path) -> Path:
    """Save a dictionary as pretty JSON (single implementation lives in ``utils``)."""
    path = Path(output_path)
    _save_json(obj, path)
    logger.info("Saved JSON -> %s", path)
    return path
