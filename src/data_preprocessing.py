"""Validate, clean and split the Telco churn data.

Stages (orchestrated by ``src/pipeline.py``):  extract -> **validate_raw** -> **clean** -> load

Design notes
------------
* ``validate_raw`` is a fail-fast pandera schema (lazy: it reports *every* problem at once):
    - closed value domains for every categorical column, add-on columns included;
    - cross-column structure in BOTH directions
        PhoneService == "No"      <=>  MultipleLines == "No phone service"
        InternetService == "No"   <=>  each add-on == "No internet service";
    - checks are ROW-LEVEL, so a failure report lists the offending rows (not a bare ``False``);
    - a data-quality gate on missing TotalCharges (``validation.max_missing_total_charges_pct``).
* TotalCharges: 35 rows are missing. Dropping them is the common shortcut; we impute instead, because
  TotalCharges ~= max(tenure, 1) * MonthlyCharges (ratio 0.93-1.07 on complete rows; tenure == 0 means
  "billed once", TotalCharges == MonthlyCharges exactly), and dropping rows silently shrinks the data.
* Target is encoded 1 = churn, 0 = stay.
* Splitting happens BEFORE any fitted transformation (scaler, encoder, SMOTE) so nothing learns from the test set.
* Engineered features are NOT stored in cleaned_data.csv: ``feature_engineering.add_features`` is applied at
  model time (and again in the dashboard), so training and serving share one implementation.
"""
from __future__ import annotations

import logging

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema
from sklearn.model_selection import train_test_split

from .extract import extract_data
from .utils import CONFIG, DATA_PROCESSED, DATA_RAW, ID_COL, RANDOM_STATE, TARGET, TEST_SIZE

logger = logging.getLogger(__name__)

CLEAN_PATH = DATA_PROCESSED / "cleaned_data.csv"

YES_NO = ["Yes", "No"]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
ADDON_LEVELS = ["Yes", "No", "No internet service"]


# --------------------------------------------------------------------------- #
# Raw-data schema
# --------------------------------------------------------------------------- #
def _implies(cond: pd.Series, then: pd.Series) -> pd.Series:
    """Row-level logical implication: True where the rule is satisfied."""
    return ~cond | then


def _row_check(fn, name: str, error: str) -> Check:
    return Check(fn, name=name, error=error)


def build_raw_schema(cfg: dict | None = None) -> DataFrameSchema:
    """Detailed schema. Limits (tenure range, max charge, missing-rate gate) come from ``config.yaml``."""
    v = (cfg or CONFIG)["validation"]
    t_lo, t_hi = v["tenure_range"]
    max_missing_pct = v["max_missing_total_charges_pct"]

    # ---- cross-column checks, one per rule and direction, all row-level ----
    frame_checks = [
        _row_check(lambda d: _implies(d["PhoneService"] == "No", d["MultipleLines"] == "No phone service"),
                   "no_phone_forces_no_phone_service", "PhoneService='No' requires MultipleLines='No phone service'"),
        _row_check(lambda d: _implies(d["PhoneService"] == "Yes", d["MultipleLines"] != "No phone service"),
                   "phone_forbids_no_phone_service", "PhoneService='Yes' forbids MultipleLines='No phone service'"),
    ]
    for col in ADDON_COLS:
        frame_checks.append(_row_check(
            lambda d, c=col: _implies(d["InternetService"] == "No", d[c] == "No internet service"),
            f"no_internet_forces_{col}", f"InternetService='No' requires {col}='No internet service'"))
        frame_checks.append(_row_check(
            lambda d, c=col: _implies(d["InternetService"] != "No", d[c] != "No internet service"),
            f"internet_forbids_{col}", f"InternetService!='No' forbids {col}='No internet service'"))
    # data-quality gate (scalar check)
    frame_checks.append(Check(
        lambda d: float(d["TotalCharges"].isna().mean() * 100) <= max_missing_pct,
        name="total_charges_missing_rate", error=f"more than {max_missing_pct}% of TotalCharges is missing"))

    return DataFrameSchema(
        columns={
            "customerID": Column(str, [Check.str_length(min_value=1)], unique=True, nullable=False),
            "gender": Column(str, Check.isin(["Male", "Female"]), nullable=False),
            "SeniorCitizen": Column(int, Check.isin([0, 1]), nullable=False),
            "Partner": Column(str, Check.isin(YES_NO), nullable=False),
            "Dependents": Column(str, Check.isin(YES_NO), nullable=False),
            "tenure": Column(int, Check.in_range(t_lo, t_hi), nullable=False, description="Months with the company"),
            "PhoneService": Column(str, Check.isin(YES_NO), nullable=False),
            "MultipleLines": Column(str, Check.isin(["Yes", "No", "No phone service"]), nullable=False),
            "InternetService": Column(str, Check.isin(["DSL", "Fiber optic", "No"]), nullable=False),
            **{c: Column(str, Check.isin(ADDON_LEVELS), nullable=False) for c in ADDON_COLS},   # <- domain check on add-ons
            "Contract": Column(str, Check.isin(["Month-to-month", "One year", "Two year"]), nullable=False),
            "PaperlessBilling": Column(str, Check.isin(YES_NO), nullable=False),
            "PaymentMethod": Column(str, Check.isin(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                                     "Credit card (automatic)"]), nullable=False),
            "MonthlyCharges": Column(float, [Check.gt(0), Check.le(v["monthly_charges_max"])], nullable=False),
            "TotalCharges": Column(float, Check.ge(0), nullable=True),   # NaN allowed here; gated by the rate check above
            "Churn": Column(str, Check.isin(YES_NO), nullable=False),
        },
        checks=frame_checks,
        strict=False,   # tolerate extra columns
        coerce=True,    # gentle int/float coercion
        name="TelcoRawSchema",
    )


def _normalise_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Type normalisation that must precede validation: strip strings, TotalCharges -> numeric (blank -> NaN)."""
    out = df.copy()
    for col in out.select_dtypes(exclude="number").columns:
        out[col] = out[col].astype("string").str.strip().astype(object)
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return out


def summarise_failures(failure_cases: pd.DataFrame) -> pd.DataFrame:
    """One line per violated rule: how many rows break it and which (pandera repeats frame-level
    checks once per column, so we de-duplicate on (check, row))."""
    fc = failure_cases.drop_duplicates(subset=["check", "index"])
    rows = []
    for check, g in fc.groupby("check", dropna=False):
        idx = sorted(int(i) for i in g["index"].dropna().unique())
        rows.append({"rule": check, "n_rows": len(idx) if idx else 1, "example_rows": idx[:5]})
    return pd.DataFrame(rows).sort_values("n_rows", ascending=False).reset_index(drop=True)


def validate_raw(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Validate raw data (lazy: every failure is collected). Returns the normalised frame.

    On failure: logs one line per violated rule plus the first 15 offending (rule, row) pairs, then re-raises
    ``pandera.errors.SchemaErrors`` (its ``failure_cases`` attribute has the full detail).
    """
    logger.info("Validating raw data against the pandera schema (lazy mode) ...")
    normalised = _normalise_raw(df)
    try:
        validated = build_raw_schema(cfg).validate(normalised, lazy=True)
    except pa.errors.SchemaErrors as err:
        summary = summarise_failures(err.failure_cases)
        offenders = err.failure_cases.drop_duplicates(subset=["check", "index"])[["check", "index", "failure_case"]].head(15)
        logger.error("Schema validation FAILED - %d rule(s) violated:\n%s\nFirst 15 (rule, row) failures:\n%s",
                     len(summary), summary.to_string(index=False), offenders.to_string(index=False))
        raise
    logger.info("Schema validation passed - %d rows, %d columns", len(validated), validated.shape[1])
    return validated


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def load_raw(path=DATA_RAW) -> pd.DataFrame:
    return extract_data(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy: stripped strings, numeric TotalCharges (imputed), 0/1 target."""
    df = _normalise_raw(df)

    # Impute missing TotalCharges from max(tenure, 1) * MonthlyCharges
    missing = df["TotalCharges"].isna()
    n_missing = int(missing.sum())
    if n_missing:
        logger.warning("Imputing %d missing TotalCharges value(s) from max(tenure,1) * MonthlyCharges", n_missing)
        months_billed = df.loc[missing, "tenure"].clip(lower=1)
        df.loc[missing, "TotalCharges"] = (months_billed * df.loc[missing, "MonthlyCharges"]).round(2)

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    logger.info("Cleaning done - shape=%s, churn_rate=%.2f%%", df.shape, df[TARGET].mean() * 100)
    return df


def validate(df: pd.DataFrame) -> None:
    """Cheap post-cleaning invariants (the structural rules are already enforced by the raw schema)."""
    assert df[ID_COL].is_unique, "customerID must be unique"
    assert df.isna().sum().sum() == 0, "no missing values expected after cleaning"
    assert set(df[TARGET].unique()) <= {0, 1}, "target must be 0/1"
    assert (df["TotalCharges"] > 0).all(), "TotalCharges must be positive after imputation"


def data_quality_report(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    """Small dict of facts about what cleaning changed (used in notebook 01, the ETL log and README)."""
    tc = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "total_charges_missing": int(tc.isna().sum()),
        "total_charges_missing_with_tenure0": int((tc.isna() & (raw["tenure"] == 0)).sum()),
        "tenure_zero_rows": int((raw["tenure"] == 0).sum()),
        "monthly_charges_at_cap": int((raw["MonthlyCharges"] == raw["MonthlyCharges"].max()).sum()),
        "monthly_charges_cap_value": float(raw["MonthlyCharges"].max()),
        "churn_rate": float(cleaned[TARGET].mean()),
    }


# --------------------------------------------------------------------------- #
# Data-quality scorecard (the six classic dimensions)
# --------------------------------------------------------------------------- #
def _schema_violating_rows(df: pd.DataFrame, cfg: dict | None = None) -> set[int]:
    """Row indices that break any pandera rule (empty set = clean)."""
    try:
        build_raw_schema(cfg).validate(_normalise_raw(df), lazy=True)
    except pa.errors.SchemaErrors as err:
        return {int(i) for i in err.failure_cases["index"].dropna().unique()}
    return set()


def quality_scorecard(raw: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Score the RAW data on completeness, uniqueness, validity, consistency, accuracy (plausibility) and timeliness.

    Status: PASS = meets expectation, WARN = usable but worth knowing, FAIL = breaks a rule, N/A = cannot be assessed.
    "Accuracy" cannot be proven without an external source of truth, so we test *plausibility*: internal reconciliation
    (TotalCharges vs tenure x MonthlyCharges) and signs of artificial censoring.
    """
    v = (cfg or CONFIG)["validation"]
    n = len(raw)
    norm = _normalise_raw(raw)
    rows: list[dict] = []

    def add(dim, check, value, expectation, status, note=""):
        rows.append({"dimension": dim, "check": check, "value": value, "expectation": expectation, "status": status, "note": note})

    # 1. Completeness
    miss_pct = float(norm["TotalCharges"].isna().mean() * 100)
    other_missing = int(norm.drop(columns="TotalCharges").isna().sum().sum())
    add("Completeness", "Missing TotalCharges (%)", round(miss_pct, 3), f"<= {v['max_missing_total_charges_pct']}%",
        "PASS" if miss_pct == 0 else ("WARN" if miss_pct <= v["max_missing_total_charges_pct"] else "FAIL"),
        "imputed from max(tenure,1) x MonthlyCharges" if miss_pct else "")
    add("Completeness", "Missing cells in all other columns", other_missing, "0", "PASS" if other_missing == 0 else "FAIL")

    # 2. Uniqueness
    dup_id = int(norm[ID_COL].duplicated().sum()); dup_rows = int(norm.drop(columns=ID_COL).duplicated().sum())
    add("Uniqueness", "Duplicate customerID", dup_id, "0", "PASS" if dup_id == 0 else "FAIL")
    add("Uniqueness", "Duplicate records (ignoring ID)", dup_rows, "0", "PASS" if dup_rows == 0 else "WARN")

    # 3. Validity (domains and ranges) and 4. Consistency (cross-column) - both enforced by the pandera schema
    bad = _schema_violating_rows(raw, cfg)
    add("Validity + Consistency", "Rows breaking any schema rule (domains, ranges, cross-column)", len(bad), "0", "PASS" if not bad else "FAIL",
        "pandera schema: closed domains, tenure/charge ranges, phone/internet rules in both directions")

    # 5. Accuracy (plausibility)
    comp = norm.dropna(subset=["TotalCharges"])
    ratio = comp["TotalCharges"] / (comp["tenure"].clip(lower=1) * comp["MonthlyCharges"])
    off = int(((ratio < 0.90) | (ratio > 1.10)).sum())
    add("Accuracy (plausibility)", "TotalCharges vs max(tenure,1) x MonthlyCharges outside +/-10%", off, "0", "PASS" if off == 0 else "WARN",
        f"observed ratio range {ratio.min():.2f}-{ratio.max():.2f}")
    cap = float(norm["MonthlyCharges"].max()); at_cap = float((norm["MonthlyCharges"] == cap).mean() * 100)
    add("Accuracy (plausibility)", f"Share of MonthlyCharges exactly at the maximum ({cap})", round(at_cap, 1), "< 5%",
        "PASS" if at_cap < 5 else "WARN", "values piled at the maximum indicate clipping/censoring -> price effects cannot be estimated")

    # 6. Timeliness
    add("Timeliness", "Snapshot date / event timestamps available", "none", "a refresh date or event time", "N/A",
        "single snapshot: cannot check freshness or build time-aware (as-of) features")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Split & entry points
# --------------------------------------------------------------------------- #
def split_data(df: pd.DataFrame, test_size: float | None = None,
               random_state: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train / test split (the test set is touched exactly once, at the end). Defaults come from config.yaml."""
    train, test = train_test_split(df, test_size=test_size or TEST_SIZE, stratify=df[TARGET],
                                   random_state=RANDOM_STATE if random_state is None else random_state)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def run() -> pd.DataFrame:
    """Raw CSV -> validated -> cleaned CSV in data/processed/ (delegates to the ETL orchestrator)."""
    from .pipeline import run_etl  # local import: pipeline imports this module

    return pd.read_csv(run_etl())


def load_clean() -> pd.DataFrame:
    """Load the cleaned data, running the ETL first if it does not exist yet."""
    if not CLEAN_PATH.exists():
        logger.info("cleaned_data.csv not found - running ETL first")
        return run()
    return pd.read_csv(CLEAN_PATH)


if __name__ == "__main__":
    from .utils import setup_logging

    setup_logging()
    run()
