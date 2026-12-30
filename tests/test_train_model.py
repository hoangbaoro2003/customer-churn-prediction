"""Model layer: metrics, champion rule, config guards, scoring invariance."""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.data_preprocessing import clean
from src.feature_engineering import ENGINEERED_GROUPS, add_features, categorical_levels, feature_columns
from src.train_model import (FLAVOUR, MODEL_NAMES, ChurnModel, PlattCalibrator, best_f1_threshold, build_estimator,
                             cross_val_oof, evaluate, pos_weight_of, select_champion)
from src.feature_engineering import to_native_frame


# ----------------------------- pure functions ------------------------------------------------------- #
def test_select_champion_prefers_the_simpler_model_inside_the_tolerance():
    t = pd.DataFrame({"cv_auc_mean": [0.6660, 0.6665, 0.6662, 0.6680]},
                     index=["Logistic Regression", "XGBoost", "LightGBM", "CatBoost"])
    assert select_champion(t, tolerance=0.002) == "Logistic Regression"          # all within 0.002 of the best
    assert select_champion(t, tolerance=0.0005) == "CatBoost"                    # tolerance too tight -> the real best wins
    t2 = t.copy(); t2.loc["Logistic Regression", "cv_auc_mean"] = 0.60
    assert select_champion(t2, tolerance=0.002) == "LightGBM"                    # simplest among the contenders


def test_evaluate_on_perfect_and_constant_scores():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    perfect = evaluate(y, y.astype(float))
    assert perfect["roc_auc"] == 1.0 and perfect["lift_top20"] == pytest.approx(1 / y.mean())
    const = evaluate(y, np.full(len(y), y.mean()))
    assert const["roc_auc"] == 0.5 and const["brier"] == pytest.approx(y.mean() * (1 - y.mean()))


def test_best_f1_threshold_is_in_grid_and_sensible():
    rng = np.random.default_rng(0); y = (rng.uniform(size=3000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.3 * (y - 0.3) + rng.normal(0, 0.1, 3000), 0.01, 0.99)
    assert 0.05 <= best_f1_threshold(y, p) <= 0.95


def test_pos_weight_and_platt_calibrator_is_monotone():
    assert pos_weight_of(np.array([0, 0, 0, 1])) == 3.0
    rng = np.random.default_rng(1); p = rng.uniform(0.05, 0.95, 2000); y = (rng.uniform(size=2000) < p ** 2).astype(int)
    cal = PlattCalibrator().fit(p, y); out = cal.predict(np.linspace(0.05, 0.95, 50))
    assert np.all(np.diff(out) > 0) and abs(cal.predict(p).mean() - y.mean()) < 0.02


# ----------------------------- config guard -------------------------------------------------------- #
def test_unknown_engineered_group_in_config_fails_fast(monkeypatch):
    import src.train_model as tm
    from src import utils

    bad = utils.load_config(); bad["model"]["engineered_groups"] = ["lifecyle"]       # typo
    monkeypatch.setattr(utils, "CONFIG", bad)
    with pytest.raises(ValueError, match="unknown group"):
        importlib.reload(tm)
    monkeypatch.undo(); importlib.reload(tm)                                          # restore module for later tests


def test_config_groups_are_the_ones_used_by_the_trainer():
    from src import train_model as tm
    from src.utils import CONFIG
    assert tm.DEFAULT_GROUPS == CONFIG["model"]["engineered_groups"] == ["lifecycle"]
    assert tm.BALANCE is False and set(tm.DEFAULT_GROUPS) <= set(ENGINEERED_GROUPS)


# ----------------------------- fitted models ------------------------------------------------------- #
@pytest.fixture(scope="module")
def small(real_raw):
    df = add_features(clean(real_raw))
    levels = categorical_levels(df, feature_columns(list(ENGINEERED_GROUPS))[1])
    sub, _ = train_test_split(df, train_size=2500, stratify=df["Churn"], random_state=0)
    return sub.reset_index(drop=True), levels


def test_cv_logistic_regression_beats_chance_on_a_small_sample(small):
    sub, levels = small
    oof, fold_auc = cross_val_oof("Logistic Regression", sub, sub["Churn"], ["lifecycle"], levels, n_splits=3)
    assert len(oof) == len(sub) and np.all((oof > 0) & (oof < 1)) and np.mean(fold_auc) > 0.58


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_scoring_one_customer_equals_scoring_inside_a_batch(small, name):
    """Predictions must not depend on batch composition (regression test for categorical-encoding drift between
    training, batch scoring and the dashboard's single-row scoring) - for every model family."""
    sub, levels = small
    groups = ["lifecycle"]; num, cat = feature_columns(groups)
    est = build_estimator(name, num, cat)
    est.fit(to_native_frame(sub, num, cat, FLAVOUR[name], levels), sub["Churn"])
    model = ChurnModel(name, est, groups, levels)
    rows = sub.head(25)
    batch = model.predict_proba(rows)
    single = np.array([model.predict_proba(rows.iloc[[i]])[0] for i in range(len(rows))])
    np.testing.assert_allclose(single, batch, atol=1e-9)
    assert batch.min() >= 0 and batch.max() <= 1
