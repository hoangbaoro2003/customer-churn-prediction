"""Train, compare and persist the churn models.

Run end-to-end:  ``python -m src.train_model``

Protocol (the order matters - this is what keeps the test number honest)
1. Stratified 80/20 train/test split. The test set is not touched until step 4.
2. 5-fold stratified CV on the TRAIN set -> out-of-fold (OOF) probabilities per model.
3. Champion = best CV ROC-AUC, with a tie-break toward the simpler model
   (see ``select_champion``).
4. Refit the champion on the full train set, score the test set once, save artefacts.
5. Every customer gets a risk score that never comes from a model that saw their label:
   OOF score for train rows, held-out score for test rows.

Imbalance: models are trained WITHOUT class weights (``balance=False``). Notebook 03 shows
that weighting leaves ranking (AUC) unchanged but destroys probability quality (Brier gets
worse than a constant predictor); the operating point is chosen with a cost model instead.
"""
from __future__ import annotations

import hashlib
import logging
import platform
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .data_preprocessing import split_data
from .pipeline import run_etl
from .feature_engineering import (
    ENGINEERED_GROUPS,
    add_features,
    categorical_levels,
    feature_columns,
    make_linear_encoder,
    to_native_frame,
)
from .utils import (
    CONFIG,
    DATA_PROCESSED,
    DATA_RAW,
    MODELS_DIR,
    RANDOM_STATE,
    RISK_TIER_EDGES,
    TARGET,
    ensure_dirs,
    load_config,
    resolve_path,
    save_json,
    setup_logging,
)

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)

MODEL_NAMES = ["Logistic Regression", "XGBoost", "LightGBM", "CatBoost"]
FLAVOUR = {
    "Logistic Regression": "linear",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "CatBoost": "catboost",
}
_M = CONFIG["model"]
DEFAULT_GROUPS = list(_M["engineered_groups"])      # kept after the paired ablation in notebook 03
N_SPLITS = _M["n_splits"]
BALANCE = bool(_M["balance_class_weights"])         # False: class weights wreck calibration (notebook 03)
CHAMPION_TOLERANCE = _M["champion_tolerance"]

_unknown = set(DEFAULT_GROUPS) - set(ENGINEERED_GROUPS)
if _unknown:  # fail fast on a typo in config.yaml instead of silently training on the wrong features
    raise ValueError(f"config.yaml model.engineered_groups has unknown group(s) {sorted(_unknown)}; valid: {sorted(ENGINEERED_GROUPS)}")


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
PARAM_KEY = {"Logistic Regression": "logistic_regression", "XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}


def model_params(name: str, overrides: dict | None = None) -> dict:
    """Hyper-parameters of one model: config.yaml defaults, optionally overridden."""
    if name not in PARAM_KEY:
        raise ValueError(f"unknown model {name!r}; valid: {sorted(PARAM_KEY)}")
    p = dict(CONFIG["model"]["params"][PARAM_KEY[name]])
    p.update(overrides or {})
    return p


def build_estimator(name: str, num_cols: list[str], cat_cols: list[str], pos_weight: float = 1.0, balance: bool = BALANCE,
                    params: dict | None = None):
    """Return an unfitted estimator. Hyper-parameters come from ``config.yaml`` (``model.params``); ``params`` overrides them.

    Defaults are deliberately conservative: the signal in this dataset is weak (AUC ~0.66), and unregularised
    boosting overfits it (see the learning curves in notebook 04).
    """
    p = model_params(name, params)
    if name == "Logistic Regression":
        return Pipeline(
            [
                ("enc", make_linear_encoder(num_cols, cat_cols)),
                ("clf", LogisticRegression(class_weight="balanced" if balance else None, random_state=RANDOM_STATE, **p)),
            ]
        )
    if name == "XGBoost":
        return XGBClassifier(
            enable_categorical=True, tree_method="hist", max_cat_to_onehot=8, scale_pos_weight=pos_weight if balance else 1.0,
            eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0, n_jobs=-1, **p,
        )
    if name == "LightGBM":
        return LGBMClassifier(class_weight="balanced" if balance else None, random_state=RANDOM_STATE, verbose=-1, **p)
    if name == "CatBoost":
        return CatBoostClassifier(
            cat_features=cat_cols, auto_class_weights="Balanced" if balance else None, random_seed=RANDOM_STATE, verbose=0,
            allow_writing_files=False, **p,
        )
    raise ValueError(f"unknown model {name!r}")


def pos_weight_of(y: pd.Series | np.ndarray) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max(1, (y == 1).sum()))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true, p, n_bins: int = 10) -> float:
    """ECE: average gap between predicted probability and observed churn rate, over equal-width probability bins."""
    y, p = np.asarray(y_true, dtype=float), np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    ids = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    gap = [abs(p[ids == b].mean() - y[ids == b].mean()) * (ids == b).sum() for b in range(n_bins) if (ids == b).any()]
    return float(np.sum(gap) / len(y))


def evaluate(y_true, p, threshold: float = 0.5, top_frac: float = 0.20) -> dict:
    """Ranking, calibration and threshold metrics in one dict."""
    y = np.asarray(y_true)
    p = np.asarray(p)
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    n_top = max(1, int(round(top_frac * len(y))))
    top_idx = np.argsort(-p, kind="stable")[:n_top]
    prec_top = y[top_idx].mean()
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "brier_skill": 1 - brier_score_loss(y, np.clip(p, 0, 1)) / (y.mean() * (1 - y.mean())),   # = R^2 of the probabilities
        "ece": expected_calibration_error(y, p),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "threshold": threshold,
        f"precision_top{int(top_frac*100)}": prec_top,
        f"recall_top{int(top_frac*100)}": y[top_idx].sum() / y.sum(),
        f"lift_top{int(top_frac*100)}": prec_top / y.mean(),
    }


def best_f1_threshold(y_true, p) -> float:
    """Threshold that maximises F1 on the supplied (OOF) scores."""
    grid = np.linspace(0.05, 0.95, 181)
    f1s = [precision_recall_fscore_support(y_true, (p >= t).astype(int), average="binary", zero_division=0)[2]
           for t in grid]
    return float(grid[int(np.argmax(f1s))])


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def cross_val_oof(
    name: str,
    df_train: pd.DataFrame,
    y: pd.Series,
    groups: list[str] | None,
    levels: dict[str, list[str]],
    balance: bool = BALANCE,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_STATE,
    params: dict | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold probabilities and per-fold ROC-AUC for one model."""
    num_cols, cat_cols = feature_columns(groups)
    X = to_native_frame(df_train, num_cols, cat_cols, FLAVOUR[name], levels)
    yv = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    fold_auc = []
    for tr, va in skf.split(X, yv):
        est = build_estimator(name, num_cols, cat_cols, pos_weight_of(yv[tr]), balance, params)
        est.fit(X.iloc[tr], yv[tr])
        oof[va] = est.predict_proba(X.iloc[va])[:, 1]
        fold_auc.append(roc_auc_score(yv[va], oof[va]))
    return oof, fold_auc


def compare_models(
    df_train: pd.DataFrame,
    y: pd.Series,
    groups: list[str] | None,
    levels: dict[str, list[str]],
    names: list[str] = MODEL_NAMES,
    balance: bool = BALANCE,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_STATE,
    params_by_model: dict[str, dict] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """CV table (mean +/- std AUC, PR-AUC, ...) and OOF scores for each model."""
    rows, oofs = [], {}
    for name in names:
        oof, fold_auc = cross_val_oof(name, df_train, y, groups, levels, balance, n_splits=n_splits, seed=seed,
                                      params=(params_by_model or {}).get(name))
        oofs[name] = oof
        m = evaluate(y, oof, threshold=best_f1_threshold(y, oof))
        rows.append({"model": name, "cv_auc_mean": np.mean(fold_auc), "cv_auc_std": np.std(fold_auc, ddof=1), **m})
    table = pd.DataFrame(rows).set_index("model")
    return table, oofs


def select_champion(table: pd.DataFrame, tolerance: float = CHAMPION_TOLERANCE) -> str:
    """Highest mean CV AUC; if several models are within ``tolerance`` of the best,
    prefer the simplest (Logistic Regression < LightGBM < XGBoost < CatBoost).

    With a signal this weak the models are statistically tied; paying for a more
    complex model needs a real gain.
    """
    complexity = {"Logistic Regression": 0, "LightGBM": 1, "XGBoost": 2, "CatBoost": 3}
    best = table["cv_auc_mean"].max()
    contenders = table.index[table["cv_auc_mean"] >= best - tolerance]
    return min(contenders, key=lambda n: (complexity.get(n, 9), -table.loc[n, "cv_auc_mean"]))


# --------------------------------------------------------------------------- #
# Calibration helper (NOT used in the production path)
# --------------------------------------------------------------------------- #
class PlattCalibrator:
    """Monotonic sigmoid map  logit(p_raw) -> calibrated probability.

    Only used in notebook 03 to show that "class weights + recalibration" ends up equivalent to
    simply not weighting. Unweighted models are already calibrated (Platt changes Brier by < 1e-5).
    """

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p_raw, y) -> "PlattCalibrator":
        self.lr.fit(self._logit(p_raw), np.asarray(y))
        return self

    def predict(self, p_raw) -> np.ndarray:
        return self.lr.predict_proba(self._logit(p_raw))[:, 1]


# --------------------------------------------------------------------------- #
# Final model object (what the dashboard loads)
# --------------------------------------------------------------------------- #
class ChurnModel:
    """Estimator + feature schema, so scoring new customers is one call."""

    def __init__(self, name, estimator, groups, levels):
        self.name, self.estimator = name, estimator
        self.groups, self.levels = groups, levels
        self.num_cols, self.cat_cols = feature_columns(groups)

    def frame(self, df_features: pd.DataFrame) -> pd.DataFrame:
        return to_native_frame(df_features, self.num_cols, self.cat_cols, FLAVOUR[self.name], self.levels)

    def predict_proba(self, df_features: pd.DataFrame) -> np.ndarray:
        """Churn probability. ``df_features`` must already contain the engineered columns (``add_features``)."""
        return self.estimator.predict_proba(self.frame(df_features))[:, 1]


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def _sha256(path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def build_manifest(cfg: dict, champion: str, groups: list[str], n_rows: int) -> dict:
    """Lineage of one training run: what data, which config, which library versions."""
    import lightgbm, sklearn, xgboost
    import catboost

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_data_sha256_16": _sha256(resolve_path(cfg["paths"]["raw_data"])) if resolve_path(cfg["paths"]["raw_data"]).exists() else None,
        "n_rows": n_rows,
        "champion": champion,
        "engineered_groups": groups,
        "config": {k: cfg[k] for k in ("data", "model", "validation") if k in cfg},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "lightgbm": lightgbm.__version__, "catboost": catboost.__version__},
    }


def run(groups: list[str] | None = None, champion: str | None = None, configure_logging: bool = False,
        config_path=None) -> dict:
    """Full training run, driven by ``config.yaml`` (or ``config_path``): paths, split, CV, groups, balance, tolerance.

    Library callers (notebooks) stay quiet; the CLI passes ``configure_logging=True``.
    Estimator seeds are fixed at the default config's ``random_state``; the split and CV folds follow ``config_path``.
    """
    cfg = load_config(config_path)
    if configure_logging:
        setup_logging(cfg)
    processed_dir, models_dir = resolve_path(cfg["paths"]["processed_dir"]), resolve_path(cfg["paths"]["models_dir"])
    for d in (processed_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    mcfg, dcfg = cfg["model"], cfg["data"]
    groups = list(mcfg["engineered_groups"]) if groups is None else groups
    if set(groups) - set(ENGINEERED_GROUPS):
        raise ValueError(f"unknown engineered group(s) {sorted(set(groups) - set(ENGINEERED_GROUPS))}; valid: {sorted(ENGINEERED_GROUPS)}")
    balance, n_splits, seed = bool(mcfg["balance_class_weights"]), mcfg["n_splits"], dcfg["random_state"]
    risk_edges = mcfg["risk_tier_edges"]

    cleaned_path = processed_dir / "cleaned_data.csv"
    if not cleaned_path.exists():
        logger.info("cleaned_data.csv not found - running the ETL first")
        run_etl(config_path)
    df = add_features(pd.read_csv(cleaned_path))
    # Fixed level sets for every categorical column any feature group could add (schema, not target)
    levels = categorical_levels(df, feature_columns(list(ENGINEERED_GROUPS))[1])

    train, test = split_data(df, test_size=dcfg["test_size"], random_state=seed)
    y_tr, y_te = train[TARGET], test[TARGET]
    logger.info("Train=%d  Test=%d  churn_rate=%.2f%%  groups=%s  balance=%s  n_splits=%d", len(train), len(test),
                df[TARGET].mean() * 100, groups, balance, n_splits)

    # 2. cross-validated comparison on train only
    params_by_model = {n: cfg["model"]["params"][PARAM_KEY[n]] for n in MODEL_NAMES}           # honour a custom config's hyper-parameters
    table, oofs = compare_models(train, y_tr, groups, levels, balance=balance, n_splits=n_splits, seed=seed, params_by_model=params_by_model)
    logger.info("CV comparison:\n%s", table[["cv_auc_mean", "cv_auc_std", "pr_auc", "brier"]].round(4).to_string())

    # 3. champion
    champion = champion or select_champion(table, tolerance=mcfg["champion_tolerance"])
    logger.info("Champion selected: %s", champion)

    # 4. refit on full train, score test once
    num_cols, cat_cols = feature_columns(groups)
    est = build_estimator(champion, num_cols, cat_cols, pos_weight_of(y_tr), balance, params_by_model[champion])
    est.fit(to_native_frame(train, num_cols, cat_cols, FLAVOUR[champion], levels), y_tr)
    model = ChurnModel(champion, est, groups, levels)
    p_test = model.predict_proba(test)

    thr = best_f1_threshold(y_tr, oofs[champion])
    test_metrics = evaluate(y_te, p_test, threshold=thr)
    logger.info("Test metrics: %s", {k: round(float(v), 4) for k, v in test_metrics.items()})

    # 5. risk score for every customer (OOF for train, held-out for test)
    scored = pd.concat(
        [
            train.assign(churn_probability=oofs[champion], split="train_oof"),
            test.assign(churn_probability=p_test, split="test"),
        ],
        ignore_index=True,
    )
    scored["churn_risk_tier"] = pd.cut(
        scored["churn_probability"], bins=[0, *risk_edges, 1.0], labels=["Low", "Medium", "High"], include_lowest=True,
    ).astype(str)
    scored.to_csv(processed_dir / "scored_customers.csv", index=False, encoding="utf-8-sig")

    joblib.dump(model, models_dir / "churn_model.joblib")
    table.to_csv(models_dir / "cv_comparison.csv", encoding="utf-8-sig")
    save_json(
        {"champion": champion, "groups": groups, "f1_threshold": thr, "risk_tier_edges": risk_edges,
         "test_metrics": test_metrics,
         "cv": table[["cv_auc_mean", "cv_auc_std", "pr_auc", "brier"]].round(5).to_dict("index")},
        models_dir / "metrics.json",
    )
    save_json(build_manifest(cfg, champion, groups, len(df)), models_dir / "run_manifest.json")
    logger.info("Training finished: model, metrics, manifest and %s scored customers saved to %s", f"{len(scored):,}", models_dir)
    return {"model": model, "table": table, "test_metrics": test_metrics}


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Train and compare the churn models (config-driven).")
    ap.add_argument("--config", default=None, help="path to a config YAML (default: project config.yaml)")
    args = ap.parse_args(argv)
    run(configure_logging=True, config_path=args.config)


if __name__ == "__main__":
    # Import via the package so the pickled ChurnModel lives in 'src.train_model', NOT in '__main__'.
    # (When this file runs as `python -m src.train_model`, classes defined here belong to '__main__' and a model pickled
    # from it cannot be loaded by any other process, e.g. the Streamlit dashboard.)
    from src.train_model import main as _main

    _main()
