"""ETL orchestration end to end, in an isolated temp directory (never touches the real data/ folder)."""
from __future__ import annotations

import json

import pandas as pd
import pandera.pandas as pa
import pytest
import yaml

from src.pipeline import run_etl
from src.utils import load_config


@pytest.fixture
def etl_env(tmp_path, real_raw):
    """A config whose absolute paths point into tmp_path, plus a 600-row raw sample."""
    raw = tmp_path / "raw.csv"
    real_raw.head(600).to_csv(raw, index=False)
    cfg = load_config()
    cfg["paths"].update(raw_data=str(raw), processed_dir=str(tmp_path / "proc"), models_dir=str(tmp_path / "m"),
                        reports_dir=str(tmp_path / "r"), figures_dir=str(tmp_path / "f"), logs_dir=str(tmp_path / "logs"))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, cfg_path, raw


def test_etl_writes_clean_data_and_quality_report(etl_env):
    tmp, cfg_path, _ = etl_env
    out = run_etl(cfg_path)
    assert out == tmp / "proc" / "cleaned_data.csv"
    df = pd.read_csv(out)
    assert len(df) == 600 and df["Churn"].isin([0, 1]).all() and df["TotalCharges"].notna().all()
    rep = json.loads((tmp / "proc" / "data_quality_report.json").read_text(encoding="utf-8"))
    assert rep["rows"] == 600 and 0 < rep["churn_rate"] < 1


def test_etl_is_idempotent(etl_env):
    _, cfg_path, _ = etl_env
    a = pd.read_csv(run_etl(cfg_path)); b = pd.read_csv(run_etl(cfg_path))
    pd.testing.assert_frame_equal(a, b)


def test_etl_fails_fast_and_writes_nothing_on_invalid_data(etl_env):
    tmp, cfg_path, raw = etl_env
    bad = pd.read_csv(raw); bad.loc[3, "Contract"] = "Weekly"
    bad.to_csv(raw, index=False)
    with pytest.raises(pa.errors.SchemaErrors):
        run_etl(cfg_path)
    assert not (tmp / "proc" / "cleaned_data.csv").exists()          # no partial / poisoned output


def test_etl_raises_clear_error_for_missing_or_empty_input(etl_env):
    tmp, cfg_path, raw = etl_env
    raw.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        run_etl(cfg_path)
    raw.unlink()
    with pytest.raises(FileNotFoundError):
        run_etl(cfg_path)
