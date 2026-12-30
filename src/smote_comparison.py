"""Leakage-safe SMOTENC comparison for the four project classifiers.

Run from the project root: python -m src.smote_comparison
Only the selected SMOTENC model is evaluated on the held-out test set.
Existing production model artifacts are preserved.
"""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier
from .data_preprocessing import split_data
from .feature_engineering import add_features, feature_columns
from .pipeline import run_etl
from .train_model import MODEL_NAMES, best_f1_threshold, evaluate, select_champion
from .utils import PROJECT_ROOT, TARGET, load_config, resolve_path

logger = logging.getLogger(__name__)


def _make_classifier(name: str, cfg: dict, seed: int):
    params = cfg["model"]["params"]
    if name == "Logistic Regression":
        return LogisticRegression(random_state=seed, **params["logistic_regression"])
    if name == "XGBoost":
        return XGBClassifier(enable_categorical=False, tree_method="hist", eval_metric="logloss",
                             random_state=seed, verbosity=0, n_jobs=-1, **params["xgboost"])
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, verbose=-1, **params["lightgbm"])
    if name == "CatBoost":
        return CatBoostClassifier(random_seed=seed, verbose=0, allow_writing_files=False,
                                  **params["catboost"])
    raise ValueError(f"Unknown model: {name}")


def build_smote_pipeline(name: str, numeric_cols: list[str], categorical_cols: list[str], cfg: dict, seed: int):
    """Fit imputers/scaler/encoders and SMOTENC only on each training fold."""
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64)),
    ])
    pre = ColumnTransformer([("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)],
                            remainder="drop", sparse_threshold=0)
    n_num, n_cat = len(numeric_cols), len(categorical_cols)
    cat_idx = list(range(n_num, n_num + n_cat))
    sampler = SMOTENC(categorical_features=cat_idx, random_state=seed, sampling_strategy="auto", k_neighbors=5)
    post = ColumnTransformer([
        ("num", "passthrough", list(range(n_num))),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat_idx),
    ], remainder="drop", sparse_threshold=0)
    return Pipeline([("pre_smote", pre), ("smote", sampler), ("post_smote", post),
                     ("model", _make_classifier(name, cfg, seed))])


def _load_features(cfg: dict, config_path=None) -> pd.DataFrame:
    path = resolve_path(cfg["paths"]["processed_dir"]) / "cleaned_data.csv"
    if not path.exists():
        run_etl(config_path=config_path)
    return add_features(pd.read_csv(path))


def run(config_path=None) -> dict:
    cfg = load_config(config_path)
    seed = int(cfg["data"]["random_state"])
    num_cols, cat_cols = feature_columns(list(cfg["model"]["engineered_groups"]))
    df = _load_features(cfg, config_path)
    train, test = split_data(df, test_size=cfg["data"]["test_size"], random_state=seed)
    cols = num_cols + cat_cols
    X_train, y_train = train[cols], train[TARGET].astype(int).to_numpy()
    X_test, y_test = test[cols], test[TARGET].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=int(cfg["model"]["n_splits"]), shuffle=True, random_state=seed)
    oof_by_model, rows = {}, []

    for name in MODEL_NAMES:
        logger.info("SMOTENC CV: %s", name)
        oof = np.zeros(len(X_train), dtype=float)
        fold_auc, fold_ap = [], []
        for fold, (fit_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
            estimator = build_smote_pipeline(name, num_cols, cat_cols, cfg, seed + fold)
            estimator.fit(X_train.iloc[fit_idx], y_train[fit_idx])
            p = estimator.predict_proba(X_train.iloc[val_idx])[:, 1]
            oof[val_idx] = p
            fold_auc.append(roc_auc_score(y_train[val_idx], p))
            fold_ap.append(average_precision_score(y_train[val_idx], p))
        threshold = best_f1_threshold(y_train, oof)
        m = evaluate(y_train, oof, threshold=threshold)
        oof_by_model[name] = oof
        rows.append({"model": name, "cv_roc_auc_mean": float(np.mean(fold_auc)),
                     "cv_roc_auc_std": float(np.std(fold_auc, ddof=1)),
                     "cv_pr_auc_mean": float(np.mean(fold_ap)), "oof_roc_auc": float(m["roc_auc"]),
                     "oof_pr_auc": float(m["pr_auc"]), "oof_precision": float(m["precision"]),
                     "oof_recall": float(m["recall"]), "oof_f1": float(m["f1"]),
                     "oof_accuracy": float(accuracy_score(y_train, oof >= threshold)),
                     "oof_threshold": float(threshold), "oof_brier": float(m["brier"])})
    table = pd.DataFrame(rows).set_index("model")
    selection_table = table.rename(columns={"cv_roc_auc_mean": "cv_auc_mean"})
    champion = select_champion(selection_table, tolerance=float(cfg["model"]["champion_tolerance"]))
    threshold = float(table.loc[champion, "oof_threshold"])

    # First and only look at test probabilities, after model and threshold selection.
    final_model = build_smote_pipeline(champion, num_cols, cat_cols, cfg, seed)
    final_model.fit(X_train, y_train)
    test_probability = final_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_probability, threshold=threshold)
    test_metrics["accuracy"] = float(accuracy_score(y_test, test_probability >= threshold))
    tn, fp, fn, tp = confusion_matrix(y_test, test_probability >= threshold, labels=[0, 1]).ravel()
    confusion = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    reports = resolve_path(cfg["paths"]["reports_dir"]); models = resolve_path(cfg["paths"]["models_dir"])
    processed = resolve_path(cfg["paths"]["processed_dir"])
    for folder in (reports, models, processed): folder.mkdir(parents=True, exist_ok=True)
    cv_path = reports / "smote_cv_comparison.csv"
    table.to_csv(cv_path, encoding="utf-8-sig")
    oof_frame = pd.DataFrame({"customerID": train["customerID"], TARGET: y_train})
    for model_name, scores in oof_by_model.items():
        oof_frame[f"prob_{model_name.lower().replace(' ', '_')}"] = scores
    oof_frame.to_csv(processed / "smote_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"customerID": test["customerID"], TARGET: y_test, "churn_probability": test_probability,
                  "threshold": threshold, "predicted_churn": (test_probability >= threshold).astype(int)}).to_csv(
                      processed / "smote_test_predictions.csv", index=False, encoding="utf-8-sig")
    model_path = models / "smote_churn_model.joblib"
    joblib.dump(final_model, model_path)
    results = {
        "experiment": "SMOTENC leakage-safe comparison", "dataset": cfg["paths"]["raw_data"],
        "rows": int(len(df)), "train_rows": int(len(train)), "test_rows": int(len(test)),
        "positive_rate_train": float(y_train.mean()), "positive_rate_test": float(y_test.mean()),
        "sampler": "SMOTENC inside each training fold; categorical values preserved",
        "selection_rule": "highest mean stratified CV ROC-AUC; project simplicity tie-break",
        "threshold_rule": "max F1 using selected model training OOF probabilities",
        "champion": champion, "threshold": threshold,
        "random_state": seed, "cv_folds": int(cfg["model"]["n_splits"]), "test_size": float(cfg["data"]["test_size"]),
        "smotenc_params": {"sampling_strategy": "auto", "k_neighbors": 5},
        "model_params": cfg["model"]["params"],
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "test_confusion_matrix": confusion, "test_scored_once": True,
        "artifacts": {"cv": str(cv_path.relative_to(PROJECT_ROOT)),
                      "oof_predictions": "data/processed/smote_oof_predictions.csv",
                      "test_predictions": "data/processed/smote_test_predictions.csv",
                      "model": str(model_path.relative_to(PROJECT_ROOT))},
    }
    (reports / "smote_test_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SMOTENC cross-validation (train only)")
    print(table[["cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "oof_precision", "oof_recall",
                 "oof_f1", "oof_accuracy", "oof_threshold", "oof_brier"]].round(4).to_string())
    print(f"\nSelected on CV only: {champion}; OOF threshold={threshold:.3f}")
    print("Held-out test for selected model only:")
    print(json.dumps({"metrics": results["test_metrics"], "confusion_matrix": confusion}, indent=2))
    print(f"\nSaved results: {reports / 'smote_cv_comparison.csv'} and {reports / 'smote_test_metrics.json'}")
    return {"cv": table, "champion": champion, "test_metrics": test_metrics,
            "confusion_matrix": confusion, "threshold": threshold, "model": final_model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="config YAML (default: project config.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run(args.config)

if __name__ == "__main__":
    main()
