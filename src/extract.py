"""Extractor: safe loading of raw data with logging and error handling."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def extract_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load raw CSV with clear error messages and structured logging.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the file is empty or unreadable.
    """
    path = Path(file_path)
    logger.info("Reading raw data from %s", path.resolve())

    if not path.exists():
        msg = f"Raw data file not found: {path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        logger.exception("Failed to parse CSV at %s", path)
        raise ValueError(f"Could not read CSV: {exc}") from exc

    if df.empty:
        msg = f"Raw data file is empty: {path}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Loaded successfully — shape=%s, memory=%.1f MB",
        df.shape,
        df.memory_usage(deep=True).sum() / 1e6,
    )
    return df
