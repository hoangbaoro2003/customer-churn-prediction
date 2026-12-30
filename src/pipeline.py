"""ETL orchestrator:  Extract -> Validate (pandera) -> Clean -> Load.

Run:
    python -m src.pipeline

Outputs (in ``paths.processed_dir``):
    cleaned_data.csv            validated + cleaned customers (engineered features are added later, at model time)
    data_quality_report.json    what the cleaning changed (missing TotalCharges, price cap, churn rate, ...)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from .data_preprocessing import clean, data_quality_report, quality_scorecard, validate, validate_raw
from .extract import extract_data
from .load import save_dataframe, save_json
from .utils import load_config, resolve_path, setup_logging

logger = logging.getLogger(__name__)


def run_etl(config_path: str | Path | None = None, configure_logging: bool = False) -> Path:
    """Run the full ETL and return the path of the cleaned CSV.

    ``configure_logging=True`` is used by the CLI; library callers (notebooks, tests, the trainer) keep their own handlers.
    """
    config = load_config(config_path)
    if configure_logging:
        setup_logging(config)

    raw_path = resolve_path(config["paths"]["raw_data"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    output_path = processed_dir / "cleaned_data.csv"

    logger.info("=" * 60)
    logger.info("STARTING ETL PIPELINE")
    logger.info("=" * 60)
    try:
        raw_df = extract_data(raw_path)                          # 1. Extract
        validated = validate_raw(raw_df, config)                 # 2. Validate (fail fast, lazy)
        cleaned = clean(validated)                               # 3. Clean (impute TotalCharges, encode target)
        validate(cleaned)                                        #    post-clean invariants
        saved = save_dataframe(cleaned, output_path)             # 4. Load
        report = data_quality_report(raw_df, cleaned)
        report["scorecard"] = quality_scorecard(raw_df, config).to_dict("records")
        save_json(report, processed_dir / "data_quality_report.json")
        logger.info("ETL PIPELINE COMPLETED SUCCESSFULLY -> %s", saved)
        return saved
    except Exception:
        logger.critical("ETL PIPELINE FAILED", exc_info=True)
        raise


if __name__ == "__main__":
    try:
        run_etl(configure_logging=True)
    except Exception:
        sys.exit(1)
