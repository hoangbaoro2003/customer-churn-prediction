"""ChurnPreprocessor: train-only learning, per-fold safety, optional clipping."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import clean, split_data
from src.feature_engineering import add_features, feature_columns, make_linear_encoder
from src.preprocessing import ChurnPreprocessor

NUM, CAT = ["x", "price"], ["color", "flag"]


@pytest.fixture
def toy():
    return pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0], "price": [10.0, 20.0, 30.0, 40.0, 50.0],
                         "color": ["r", "g", "b", "r", "r"], "flag": ["Yes", "No", "Yes", "No", "Yes"]})


@pytest.fixture(scope="module")
def real(real_raw):
    df = add_features(clean(real_raw)); tr, te = split_data(df); num, cat = feature_columns(["lifecycle"])
    return tr, te, num, cat


# --------------------------------------------------------------- equivalence with the plain encoder
def test_default_output_equals_a_plain_columntransformer(real):
    tr, te, num, cat = real
    old = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat)],
                            verbose_feature_names_out=False).set_output(transform="pandas").fit(tr)
    new = make_linear_encoder(num, cat).fit(tr)
    a, b = old.transform(te), new.transform(te)
    assert list(a.columns) == list(b.columns)
    np.testing.assert_array_equal(a.to_numpy(float), b.to_numpy(float))


# --------------------------------------------------------------- statistics come from fit data only
def test_scaler_and_imputation_values_come_from_the_training_data_not_the_test_data(toy):
    p = ChurnPreprocessor(NUM, CAT).fit(toy.iloc[:4])                         # first 4 rows only
    assert p.impute_values_["x"] == 2.5 and p.impute_values_["color"] == "r"
    shifted = toy.iloc[4:].copy(); shifted["x"] = 1e6                          # a wild test batch must not change anything learned
    out = p.transform(shifted)
    mean, std = toy.iloc[:4]["x"].mean(), toy.iloc[:4]["x"].std(ddof=0)
    assert out["x"].iloc[0] == pytest.approx((1e6 - mean) / std)
    assert p.impute_values_["x"] == 2.5


def test_blank_that_first_appears_at_scoring_time_is_filled_from_train(toy):
    p = ChurnPreprocessor(NUM, CAT).fit(toy)                                   # no blanks while fitting
    new = toy.iloc[[0]].copy(); new["price"] = np.nan; new["color"] = None
    out = p.transform(new)
    assert not out.isna().any().any()
    assert out["price"].iloc[0] == pytest.approx(0.0)                          # median of train prices (30) scales to 0


def test_unseen_category_becomes_all_zeros(toy):
    p = ChurnPreprocessor(NUM, CAT).fit(toy)
    new = toy.iloc[[0]].copy(); new["color"] = "never seen"
    out = p.transform(new)
    assert out[[c for c in out.columns if c.startswith("color_")]].to_numpy().sum() == 0


def test_transform_before_fit_is_an_error(toy):
    with pytest.raises(RuntimeError):
        ChurnPreprocessor(NUM, CAT).transform(toy)


# --------------------------------------------------------------- optional clipping
def test_clipping_is_off_by_default_and_uses_train_bounds_when_on(toy):
    off = ChurnPreprocessor(NUM, CAT).fit(toy)
    assert off.clip_bounds_ == {}
    on = ChurnPreprocessor(NUM, CAT, clip_cols=["x"]).fit(toy.iloc[:4])          # train x = 1..4 -> Q1 1.75, Q3 3.25, IQR 1.5
    lo, hi = on.clip_bounds_["x"]
    assert (lo, hi) == (pytest.approx(1.75 - 2.25), pytest.approx(3.25 + 2.25))
    test_row = toy.iloc[[4]]                                                      # x = 100 -> must be clipped to the TRAIN upper bound
    off_val = ChurnPreprocessor(NUM, CAT).fit(toy.iloc[:4]).transform(test_row)["x"].iloc[0]
    on_val = on.transform(test_row)["x"].iloc[0]
    assert on_val < off_val


def test_default_config_leaves_the_data_untouched_by_clipping():
    assert make_linear_encoder(NUM, CAT).clip_cols == ()


def test_iqr_rule_would_alter_legitimate_cheap_plan_customers_and_nothing_else(real):
    """Locks in the notebook-03 finding: IQR clipping never touches tenure / TotalCharges, and on MonthlyCharges it only lifts
    the cheapest (phone-only) plans because the real issue is a price CAP, not outliers."""
    tr, _, num, cat = real
    p = ChurnPreprocessor(num, cat, clip_cols=["MonthlyCharges", "tenure", "TotalCharges"]).fit(tr)
    for col in ("tenure", "TotalCharges"):
        lo, hi = p.clip_bounds_[col]; assert ((tr[col] < lo) | (tr[col] > hi)).sum() == 0
    lo, hi = p.clip_bounds_["MonthlyCharges"]
    changed = tr[(tr["MonthlyCharges"] < lo) | (tr["MonthlyCharges"] > hi)]
    assert 200 < len(changed) < 500 and (changed["MonthlyCharges"] < lo).all()          # all on the LOW side
    assert (changed["InternetService"] == "No").all()                                      # genuine phone-only plans
    assert hi > tr["MonthlyCharges"].max()                                                 # the cap is never reached by the rule


# --------------------------------------------------------------- scikit-learn contract and per-fold safety
def test_is_a_proper_sklearn_transformer(toy):
    p = ChurnPreprocessor(NUM, CAT, clip_cols=["x"])
    c = clone(p); assert c.get_params()["clip_cols"] == ["x"] and not hasattr(c, "encoder_")
    assert list(p.fit(toy).get_feature_names_out()) == list(p.transform(toy).columns)


def test_inside_a_pipeline_it_is_refitted_on_each_training_fold(real):
    tr, _, num, cat = real
    seen = []

    class Spy(ChurnPreprocessor):
        def fit(self, X, y=None):
            seen.append(set(X.index)); return super().fit(X, y)

    pipe = Pipeline([("enc", Spy(num, cat)), ("clf", LogisticRegression(max_iter=500))])
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(tr, tr["Churn"]))
    cross_val_predict(pipe, tr.head(3000)[num + cat], tr.head(3000)["Churn"], cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")
    assert len(seen) == 3
    for fit_idx, (_, va) in zip(seen, StratifiedKFold(3, shuffle=True, random_state=0).split(tr.head(3000), tr.head(3000)["Churn"])):
        assert fit_idx.isdisjoint(set(tr.head(3000).index[va]))                  # a fold's preprocessor never saw its own validation rows
