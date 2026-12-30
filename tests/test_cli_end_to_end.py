"""The real CLI route (`python -m src.train_model --config ...`) in an isolated temp dir, then a fresh-process model load.

Guards two bugs found while merging:
  1. a model pickled from `python -m src.train_model` referenced `__main__.ChurnModel` -> unloadable by the dashboard;
  2. `--config` paths must really redirect outputs (it must never overwrite the project's own artefacts).
"""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from src.utils import MODELS_DIR, PROJECT_ROOT, DATA_PROCESSED, load_config


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory, real_raw):
    tmp = tmp_path_factory.mktemp("cli")
    raw = tmp / "raw.csv"
    real_raw.head(1500).to_csv(raw, index=False)
    cfg = load_config()
    cfg["paths"].update(raw_data=str(raw), processed_dir=str(tmp / "proc"), models_dir=str(tmp / "models"),
                        reports_dir=str(tmp / "r"), figures_dir=str(tmp / "f"), logs_dir=str(tmp / "logs"))
    cfg["model"]["n_splits"] = 2                                   # keep the test fast
    cfg_path = tmp / "cfg.yaml"; cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    watched = [MODELS_DIR / "churn_model.joblib", MODELS_DIR / "metrics.json", DATA_PROCESSED / "scored_customers.csv"]
    before = {p: p.stat().st_mtime_ns for p in watched if p.exists()}
    proc = subprocess.run([sys.executable, "-m", "src.train_model", "--config", str(cfg_path)], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, timeout=600)
    return tmp, proc, before, watched


def test_cli_succeeds_and_writes_only_into_the_configured_dirs(cli_run):
    tmp, proc, before, watched = cli_run
    assert proc.returncode == 0, proc.stderr[-2000:]
    for f in ("cleaned_data.csv", "scored_customers.csv", "data_quality_report.json"):
        assert (tmp / "proc" / f).exists(), f
    for f in ("churn_model.joblib", "metrics.json", "run_manifest.json", "cv_comparison.csv"):
        assert (tmp / "models" / f).exists(), f
    assert {p: p.stat().st_mtime_ns for p in watched if p.exists()} == before        # real artefacts untouched
    assert (tmp / "logs" / "pipeline.log").exists()


def test_saved_model_loads_in_a_fresh_process_and_scores(cli_run):
    tmp, proc, *_ = cli_run
    assert proc.returncode == 0
    code = (
        "import sys, joblib, pandas as pd\n"
        "from src.feature_engineering import add_features\n"
        f"m = joblib.load(r'{tmp / 'models' / 'churn_model.joblib'}')\n"
        f"df = add_features(pd.read_csv(r'{tmp / 'proc' / 'cleaned_data.csv'}')).head(5)\n"
        "p = m.predict_proba(df)\n"
        "print(type(m).__module__, len(p), float(p.min()), float(p.max()))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    module, n, lo, hi = out.stdout.split()
    assert module == "src.train_model"                              # NOT '__main__'
    assert int(n) == 5 and 0 <= float(lo) <= float(hi) <= 1


def test_outputs_are_consistent(cli_run):
    tmp, proc, *_ = cli_run
    metrics = json.loads((tmp / "models" / "metrics.json").read_text(encoding="utf-8"))
    scored = pd.read_csv(tmp / "proc" / "scored_customers.csv")
    assert len(scored) == 1500 and set(scored["split"]) == {"train_oof", "test"}
    assert (scored["split"] == "test").sum() == 300
    assert scored["churn_probability"].between(0, 1).all()
    assert set(scored["churn_risk_tier"]) <= {"Low", "Medium", "High"}
    assert metrics["champion"] in ("Logistic Regression", "XGBoost", "LightGBM", "CatBoost")
    manifest = json.loads((tmp / "models" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_rows"] == 1500 and manifest["config"]["model"]["n_splits"] == 2
