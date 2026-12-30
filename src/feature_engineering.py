"""Feature engineering and model-specific encoders.

Two layers:
1. ``add_features``      - stateless, row-wise feature creation (no leakage possible).
2. ``make_linear_encoder`` /    - stateful encoders (scaler, one-hot) that are always
   ``to_native_frame``    fitted INSIDE a sklearn Pipeline / CV fold.

Each model family gets the representation it handles best:
    linear   -> one-hot + standard scaling
    xgboost  -> pandas 'category' dtype (native categorical splits)
    lightgbm -> pandas 'category' dtype (native categorical splits)
    catboost -> raw strings + ``cat_features`` (ordered target statistics)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import ChurnPreprocessor
from .utils import CONFIG

# --------------------------------------------------------------------------- #
# Column groups
# --------------------------------------------------------------------------- #
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
PROTECTION_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]

BASE_CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    *ADDON_COLS, "Contract", "PaperlessBilling", "PaymentMethod",
]
BASE_NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# Engineered columns, grouped so the notebook can ablate them one group at a time.
ENGINEERED_GROUPS: dict[str, list[str]] = {
    "avg_charge": ["AvgChargesPerMonth"],                       # a very common feature for this problem
    "service_counts": ["n_addons", "n_protection", "charge_per_service"],
    "billing_flags": ["is_autopay"],
    "lifecycle": ["is_new_customer", "tenure_group"],
    "interactions": ["is_mtm", "mtm_fiber"],
}
ENGINEERED_NUMERIC = ["AvgChargesPerMonth", "n_addons", "n_protection", "charge_per_service",
                      "is_autopay", "is_new_customer", "is_mtm", "mtm_fiber"]
ENGINEERED_CATEGORICAL = ["tenure_group"]

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features. Safe to apply before the train/test split (no statistics are learned)."""
    out = df.copy()

    # A very common feature for this problem. Note: TotalCharges ~ tenure * MonthlyCharges, so this is
    # almost a copy of MonthlyCharges; the ablation in notebook 03 checks whether it earns its place.
    out["AvgChargesPerMonth"] = out["TotalCharges"] / (out["tenure"] + 1)

    # Service depth: customers with more services are more embedded.
    out["n_addons"] = (out[ADDON_COLS] == "Yes").sum(axis=1)
    out["n_protection"] = (out[PROTECTION_COLS] == "Yes").sum(axis=1)
    n_services = (
        (out["PhoneService"] == "Yes").astype(int) + (out["InternetService"] != "No").astype(int) + out["n_addons"]
    )
    out["charge_per_service"] = out["MonthlyCharges"] / n_services.clip(lower=1)

    # Billing friction
    out["is_autopay"] = out["PaymentMethod"].str.contains("automatic", case=False).astype(int)

    # Lifecycle
    out["is_new_customer"] = (out["tenure"] <= 6).astype(int)
    out["tenure_group"] = pd.cut(out["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)

    # Hand-built interactions (trees find these alone; linear models need them)
    out["is_mtm"] = (out["Contract"] == "Month-to-month").astype(int)
    out["mtm_fiber"] = ((out["Contract"] == "Month-to-month") & (out["InternetService"] == "Fiber optic")).astype(int)
    return out


def feature_columns(groups: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists for the base set + chosen engineered groups.

    ``groups=None`` -> base features only. ``groups='all'`` is expressed as ``list(ENGINEERED_GROUPS)``.
    """
    num, cat = list(BASE_NUMERIC), list(BASE_CATEGORICAL)
    for g in groups or []:
        for c in ENGINEERED_GROUPS[g]:
            (cat if c in ENGINEERED_CATEGORICAL else num).append(c)
    return num, cat


# --------------------------------------------------------------------------- #
# Encoders per model family
# --------------------------------------------------------------------------- #
def make_linear_encoder(num_cols: list[str], cat_cols: list[str]) -> ChurnPreprocessor:
    """Impute -> (optional clip) -> one-hot + scale, as a scikit-learn transformer (see ``preprocessing.py``).

    Options come from ``config.yaml`` (``preprocessing``). Because it is a transformer, it is re-fitted on the training part of
    every CV fold when used inside a Pipeline, so no fold ever leaks statistics into its own training data.
    """
    p = CONFIG.get("preprocessing", {})
    return ChurnPreprocessor(num_cols, cat_cols, impute=p.get("impute", True), clip_cols=tuple(p.get("clip_outliers", [])),
                             iqr_k=p.get("iqr_k", 1.5), scale=p.get("scale", True))


def categorical_levels(df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """Fixed, sorted level set per categorical column (schema information, not target-derived)."""
    return {c: sorted(df[c].astype(str).unique()) for c in cat_cols}


def to_native_frame(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    flavour: str,
    levels: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Select columns and cast categoricals the way each library wants them.

    Pass ``levels`` (from :func:`categorical_levels` on the full dataset) so train, test and
    new customers all share identical category codes. Levels are schema, not target
    statistics, so this does not leak.
    """
    X = df[num_cols + cat_cols].copy()
    if flavour in ("xgboost", "lightgbm"):
        for c in cat_cols:
            dtype = pd.CategoricalDtype(levels[c]) if levels else "category"
            X[c] = X[c].astype(str).astype(dtype)
    elif flavour == "catboost":
        for c in cat_cols:
            X[c] = X[c].astype(str)
    return X
