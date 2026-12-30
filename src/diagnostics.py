"""Model health checks: "are the models tied because the data is limiting, or because the code is wrong?"

Four independent checks (all reusable from notebook 04):

1. ``planted_signal_check``   Replace the target with a KNOWN rule on the same features and run the same pipeline code
                              (``build_estimator`` + ``to_native_frame`` + CV). If the tree models are wired correctly they must
                              clearly beat Logistic Regression on an interaction rule and tie with it on an additive rule.
2. ``learning_curve_trees``   Train vs validation AUC as boosting rounds increase (the gradient-boosting analogue of epochs).
3. ``flexible_models``        Give each family more freedom (pairwise interactions, randomized search, a neural net with epochs)
                              and see whether anything exceeds the ceiling.
4. ``confusion_table``        Confusion matrices at several decision thresholds.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .feature_engineering import feature_columns, make_linear_encoder, to_native_frame
from .train_model import FLAVOUR, MODEL_NAMES, build_estimator, cross_val_oof, expected_calibration_error
from .utils import RANDOM_STATE

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 1. Planted-signal check (is the pipeline wired correctly?)
# --------------------------------------------------------------------------- #
def planted_target(df: pd.DataFrame, rule: str, seed: int = 0) -> np.ndarray:
    """A known synthetic target built from the real features.

    rule = "interaction": churn depends on an XOR of two categorical facts plus a numeric AND-condition
                           (neither can be represented by a model that is additive in the features)
    rule = "additive":    churn depends additively on three features (a linear model is the right model)
    """
    rng = np.random.default_rng(seed)
    mtm = (df["Contract"] == "Month-to-month").to_numpy().astype(float)
    fiber = (df["InternetService"] == "Fiber optic").to_numpy().astype(float)
    echeck = (df["PaymentMethod"] == "Electronic check").to_numpy().astype(float)
    new = (df["tenure"] < 12).to_numpy().astype(float)
    pricey = (df["MonthlyCharges"] > 90).to_numpy().astype(float)
    if rule == "interaction":
        xor = np.abs(mtm - fiber)                                    # 1 when exactly one of the two holds
        logit = -1.2 + 2.6 * xor + 2.0 * (new * pricey) - 1.0 * (mtm * fiber * echeck)
    elif rule == "additive":
        logit = -1.6 + 1.2 * mtm + 0.9 * fiber + 0.8 * echeck + 0.6 * new
    else:
        raise ValueError(rule)
    p = 1 / (1 + np.exp(-logit))
    return (rng.uniform(size=len(df)) < p).astype(int), p


def planted_signal_check(df_train: pd.DataFrame, groups: list[str], levels: dict, names: list[str] = MODEL_NAMES) -> pd.DataFrame:
    """CV ROC-AUC of every model on planted targets, next to the best achievable AUC (the true probabilities)."""
    rows = []
    for rule in ("interaction", "additive"):
        y, p_true = planted_target(df_train, rule)
        row = {"planted rule": rule, "best possible (true p)": roc_auc_score(y, p_true)}
        for name in names:
            oof, _ = cross_val_oof(name, df_train, pd.Series(y), groups, levels, balance=False)
            row[name] = roc_auc_score(y, oof)
        rows.append(row)
    return pd.DataFrame(rows).set_index("planted rule")


# --------------------------------------------------------------------------- #
# 2. Learning curves over boosting rounds
# --------------------------------------------------------------------------- #
def learning_curve_trees(name: str, df_train: pd.DataFrame, y: np.ndarray, groups: list[str], levels: dict,
                         max_rounds: int = 1000, step: int = 50, n_splits: int = 5) -> pd.DataFrame:
    """Mean train and validation AUC vs number of boosting rounds (same hyper-parameters as production except the round count)."""
    num, cat = feature_columns(groups)
    X = to_native_frame(df_train, num, cat, FLAVOUR[name], levels)
    grid = np.arange(step, max_rounds + 1, step)
    tr_auc, va_auc = np.zeros((n_splits, len(grid))), np.zeros((n_splits, len(grid)))
    for f, (tr, va) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y)):
        est = build_estimator(name, num, cat, params={_rounds_key(name): max_rounds}).fit(X.iloc[tr], y[tr])
        for j, k in enumerate(grid):
            tr_auc[f, j] = roc_auc_score(y[tr], _predict_at(est, name, X.iloc[tr], k))
            va_auc[f, j] = roc_auc_score(y[va], _predict_at(est, name, X.iloc[va], k))
    return pd.DataFrame({"rounds": grid, "train_auc": tr_auc.mean(0), "val_auc": va_auc.mean(0), "val_auc_std": va_auc.std(0, ddof=1)})


def _rounds_key(name: str) -> str:
    return "iterations" if name == "CatBoost" else "n_estimators"


def _predict_at(est, name: str, X: pd.DataFrame, k: int) -> np.ndarray:
    if name == "XGBoost":
        return est.predict_proba(X, iteration_range=(0, int(k)))[:, 1]
    if name == "LightGBM":
        return est.predict_proba(X, num_iteration=int(k))[:, 1]
    if name == "CatBoost":
        return est.predict(X, prediction_type="Probability", ntree_end=int(k))[:, 1]
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# 3. More freedom: does anything beat the ceiling?
# --------------------------------------------------------------------------- #
def flexible_models(df_train: pd.DataFrame, y: np.ndarray, groups: list[str], levels: dict, n_iter: int = 25, n_splits: int = 5,
                    seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, dict]:
    """CV AUC of deliberately more flexible models. Returns (table, details incl. MLP per-epoch curves)."""
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    num, cat = feature_columns(groups)
    skf = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df_train, y))
    rows, details = [], {}

    def cv_auc(make, X):
        aucs = [roc_auc_score(y[va], make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]) for tr, va in skf]
        return float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    # (a) baseline logistic regression
    base = lambda: build_estimator("Logistic Regression", num, cat)
    m, s = cv_auc(base, df_train[num + cat]); rows.append({"model": "Logistic Regression (production)", "cv_auc": m, "std": s, "note": "additive in the features"})

    # (b) logistic regression + ALL pairwise interactions (L2-regularised)
    def lr_pairs():
        return Pipeline([("enc", make_linear_encoder(num, cat)), ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
                         ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=3000))])
    m, s = cv_auc(lr_pairs, df_train[num + cat]); rows.append({"model": "Logistic Regression + all pairwise interactions", "cv_auc": m, "std": s, "note": "C=0.01"})

    # (c) randomized search over a wide LightGBM space (inner objective = same 5 folds, then re-reported)
    Xl = to_native_frame(df_train, num, cat, "lightgbm", levels)
    rng = np.random.default_rng(seed); best = (-1, None, None)
    for _ in range(n_iter):
        p = dict(n_estimators=int(rng.choice([100, 200, 400, 800])), learning_rate=float(rng.choice([0.01, 0.02, 0.05, 0.1])),
                 num_leaves=int(rng.choice([4, 8, 16, 31, 63])), min_child_samples=int(rng.choice([10, 20, 50, 100, 200])),
                 subsample=float(rng.choice([0.6, 0.8, 1.0])), subsample_freq=1, colsample_bytree=float(rng.choice([0.5, 0.8, 1.0])),
                 reg_lambda=float(rng.choice([0.0, 1.0, 10.0, 50.0])))
        m_, s_ = cv_auc(lambda p=p: LGBMClassifier(random_state=seed, verbose=-1, **p), Xl)
        if m_ > best[0]:
            best = (m_, s_, p)
    rows.append({"model": f"LightGBM random search ({n_iter} configs, best)", "cv_auc": best[0], "std": best[1], "note": str({k: v for k, v in best[2].items() if k != 'subsample_freq'})})
    details["lgbm_best_params"] = best[2]

    # (d) neural network with real epochs (early stopping on an inner validation split)
    Xenc = make_linear_encoder(num, cat).fit(df_train[num + cat]).transform(df_train[num + cat])      # scaler/encoder fitted on train only for the curve plot
    mlp_aucs, curves = [], []
    for tr, va in skf:
        enc = make_linear_encoder(num, cat).fit(df_train.iloc[tr][num + cat])
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                            max_iter=300, random_state=seed).fit(enc.transform(df_train.iloc[tr][num + cat]), y[tr])
        mlp_aucs.append(roc_auc_score(y[va], mlp.predict_proba(enc.transform(df_train.iloc[va][num + cat]))[:, 1]))
        curves.append((list(mlp.loss_curve_), list(mlp.validation_scores_)))
    rows.append({"model": "Neural net MLP(64,32) with early stopping", "cv_auc": float(np.mean(mlp_aucs)), "std": float(np.std(mlp_aucs, ddof=1)),
                 "note": f"stopped after {int(np.mean([len(c[0]) for c in curves]))} epochs on average"})
    details["mlp_curves"] = curves
    return pd.DataFrame(rows).set_index("model"), details


# --------------------------------------------------------------------------- #
# 4. Confusion matrices
# --------------------------------------------------------------------------- #
def confusion_table(y_true: np.ndarray, scores: dict[str, np.ndarray], thresholds: dict[str, float]) -> pd.DataFrame:
    """One row per (model, threshold): TN, FP, FN, TP and the rates people actually quote."""
    rows = []
    for model, p in scores.items():
        for label, thr in thresholds.items():
            pred = (p >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
            rows.append({"model": model, "threshold": label, "cutoff": round(float(thr), 3), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                         "flagged %": (tp + fp) / len(y_true), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                         "specificity": tn / max(tn + fp, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Probability-quality metrics (the classification-world version of MSE / RMSE / MAE / R^2)
# --------------------------------------------------------------------------- #
def calibration_report(y_true: np.ndarray, scores: dict[str, np.ndarray], n_bins: int = 10) -> pd.DataFrame:
    """One row per model.

    brier        = MSE of the probabilities                    (lower is better)
    rmse         = sqrt(brier)
    mae          = mean |y - p|
    brier_skill  = 1 - brier / brier_of_constant_base_rate     (the R^2 of probabilities; 0 = no better than always saying the base rate)
    ece          = expected calibration error                  (0 = predicted probabilities match observed rates)
    MAPE is intentionally absent: with 0/1 labels it divides by zero for every non-churner.
    """
    y = np.asarray(y_true, dtype=float); base = y.mean() * (1 - y.mean()); rows = []
    for name, p in scores.items():
        p = np.clip(np.asarray(p, dtype=float), 0, 1); brier = float(np.mean((y - p) ** 2))
        rows.append({"model": name, "brier": brier, "rmse": brier ** 0.5, "mae": float(np.mean(np.abs(y - p))),
                     "brier_skill": 1 - brier / base, "ece": expected_calibration_error(y, p, n_bins), "mean_p": float(p.mean())})
    return pd.DataFrame(rows).set_index("model")
