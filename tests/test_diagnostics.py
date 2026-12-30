"""Model-health diagnostics and config-driven hyper-parameters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src import diagnostics as D
from src import train_model as TM
from src.data_preprocessing import clean
from src.feature_engineering import ENGINEERED_GROUPS, add_features, categorical_levels, feature_columns


@pytest.fixture(scope="module")
def small(real_raw):
    df = add_features(clean(real_raw))
    levels = categorical_levels(df, feature_columns(list(ENGINEERED_GROUPS))[1])
    sub, _ = train_test_split(df, train_size=4000, stratify=df["Churn"], random_state=0)
    return sub.reset_index(drop=True), levels


# ------------------------------- planted signal: guards against "tree models are silently broken" ----------------- #
def test_planted_targets_are_deterministic_and_have_the_intended_ceiling(small):
    sub, _ = small
    y1, p1 = D.planted_target(sub, "interaction"); y2, p2 = D.planted_target(sub, "interaction")
    assert (y1 == y2).all() and np.allclose(p1, p2)
    from sklearn.metrics import roc_auc_score
    assert 0.78 < roc_auc_score(y1, p1) < 0.87
    ya, pa = D.planted_target(sub, "additive"); assert 0.68 < roc_auc_score(ya, pa) < 0.76
    with pytest.raises(ValueError):
        D.planted_target(sub, "nope")


def test_tree_models_find_a_nonlinear_rule_that_logistic_regression_cannot(small):
    sub, levels = small
    t = D.planted_signal_check(sub, ["lifecycle"], levels, names=["Logistic Regression", "LightGBM"])
    inter, add = t.loc["interaction"], t.loc["additive"]
    assert inter["LightGBM"] - inter["Logistic Regression"] > 0.10          # trees clearly win when interactions exist
    assert inter["LightGBM"] > inter["best possible (true p)"] - 0.04        # ... and get close to the achievable ceiling
    assert abs(add["LightGBM"] - add["Logistic Regression"]) < 0.03         # ... and tie when the rule is additive
    assert add["Logistic Regression"] > add["best possible (true p)"] - 0.03


def test_learning_curve_shape(small):
    sub, levels = small
    lc = D.learning_curve_trees("LightGBM", sub, sub["Churn"].to_numpy(), ["lifecycle"], levels, max_rounds=150, step=50, n_splits=3)
    assert list(lc["rounds"]) == [50, 100, 150]
    assert lc["train_auc"].is_monotonic_increasing and (lc["train_auc"] > lc["val_auc"]).all()      # fits train better than unseen data


# ------------------------------- confusion matrices ------------------------------------------------------------ #
def test_confusion_table_counts_and_rates():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0]); p = np.array([.9, .8, .3, .7, .2, .1, .4, .6, .55, .05])
    row = D.confusion_table(y, {"m": p}, {"t": 0.5}).iloc[0]
    assert (row.TP, row.FP, row.FN, row.TN) == (3, 2, 1, 4)                  # flagged: .9 .8 .7 .6 .55
    assert row.TP + row.FP + row.FN + row.TN == len(y)
    assert row["flagged %"] == pytest.approx(0.5) and row.precision == pytest.approx(3 / 5) and row.recall == pytest.approx(3 / 4)
    assert row.specificity == pytest.approx(4 / 6)


def test_confusion_table_extreme_thresholds():
    y = np.array([1, 0, 1, 0]); p = np.array([.9, .1, .8, .2])
    flag_all = D.confusion_table(y, {"m": p}, {"t": 0.0}).iloc[0]; flag_none = D.confusion_table(y, {"m": p}, {"t": 1.01}).iloc[0]
    assert (flag_all.TP, flag_all.FP, flag_all.FN, flag_all.TN) == (2, 2, 0, 0) and flag_all.recall == 1.0
    assert (flag_none.TP, flag_none.FP, flag_none.FN, flag_none.TN) == (0, 0, 2, 2) and flag_none.precision == 0.0


# ------------------------------- hyper-parameters come from config.yaml ------------------------------------------ #
def test_defaults_are_read_from_the_config_file():
    assert TM.model_params("XGBoost")["max_depth"] == 3 and TM.model_params("LightGBM")["num_leaves"] == 8
    num, cat = feature_columns(["lifecycle"])
    assert TM.build_estimator("LightGBM", num, cat).get_params()["num_leaves"] == 8
    assert TM.build_estimator("Logistic Regression", num, cat).named_steps["clf"].C == 0.5
    assert TM.build_estimator("CatBoost", num, cat).get_params()["depth"] == 4


def test_overrides_and_config_edits_change_the_model(monkeypatch):
    num, cat = feature_columns(["lifecycle"])
    assert TM.build_estimator("XGBoost", num, cat, params={"max_depth": 6}).get_params()["max_depth"] == 6
    edited = {**TM.CONFIG, "model": {**TM.CONFIG["model"], "params": {**TM.CONFIG["model"]["params"], "lightgbm": {**TM.CONFIG["model"]["params"]["lightgbm"], "num_leaves": 31}}}}
    monkeypatch.setattr(TM, "CONFIG", edited)
    assert TM.build_estimator("LightGBM", num, cat).get_params()["num_leaves"] == 31          # editing config.yaml really changes training


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        TM.build_estimator("Random Forest", [], [])


# ------------------------------- probability-quality metrics ---------------------------------------------------- #
def test_calibration_report_matches_hand_calculation():
    y = np.array([1, 0, 1, 0]); p = np.array([0.8, 0.2, 0.6, 0.4])
    r = D.calibration_report(y, {"m": p}).iloc[0]
    assert r.brier == pytest.approx(np.mean([0.04, 0.04, 0.16, 0.16])) and r.rmse == pytest.approx(r.brier ** 0.5)
    assert r.mae == pytest.approx(0.3) and r.brier_skill == pytest.approx(1 - r.brier / 0.25)


def test_constant_base_rate_has_zero_skill_and_perfect_scores_have_skill_one():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1]); base = np.full(len(y), y.mean())
    rep = D.calibration_report(y, {"base": base, "perfect": y.astype(float)})
    assert rep.loc["base", "brier_skill"] == pytest.approx(0.0) and rep.loc["perfect", "brier_skill"] == pytest.approx(1.0)
    assert rep.loc["base", "ece"] == pytest.approx(0.0, abs=1e-12) and rep.loc["perfect", "ece"] == pytest.approx(0.0)


def test_ece_detects_overconfident_probabilities():
    rng = np.random.default_rng(0); p = rng.uniform(size=20000); y = (rng.uniform(size=20000) < p).astype(int)
    honest = TM.expected_calibration_error(y, p); inflated = TM.expected_calibration_error(y, np.clip(p + 0.2, 0, 1))
    assert honest < 0.02 and inflated > 0.1


def test_evaluate_exposes_the_new_keys_consistently_with_the_report():
    rng = np.random.default_rng(1); p = rng.uniform(size=3000); y = (rng.uniform(size=3000) < p).astype(int)
    m = TM.evaluate(y, p); r = D.calibration_report(y, {"m": p}).iloc[0]
    assert m["brier_skill"] == pytest.approx(r.brier_skill) and m["ece"] == pytest.approx(r.ece)
