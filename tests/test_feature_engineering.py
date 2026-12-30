"""Row-wise features and encoders."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import clean
from src.feature_engineering import (ENGINEERED_GROUPS, add_features, categorical_levels, feature_columns,
                                     make_linear_encoder, to_native_frame)


def test_feature_values_on_hand_built_rows(sample_raw):
    f = add_features(clean(sample_raw))
    a, b = f.iloc[0], f.iloc[1]
    assert a["n_addons"] == 1 and a["n_protection"] == 1          # OnlineBackup = Yes
    assert a["is_mtm"] == 1 and a["mtm_fiber"] == 0               # month-to-month on DSL
    assert a["is_autopay"] == 0 and a["tenure_group"] == "0-12" and a["is_new_customer"] == 1
    assert b["n_addons"] == 0 and b["is_mtm"] == 0 and b["tenure"] == 0
    # charge_per_service: phone + DSL + 1 add-on = 3 services
    assert a["charge_per_service"] == pytest.approx(29.85 / 3)
    assert b["AvgChargesPerMonth"] == pytest.approx(70.35 / 1)    # tenure 0 -> TotalCharges / (0 + 1)


def test_features_are_row_wise_batch_invariant(real_raw):
    """A row's features must not depend on which other rows are in the batch (no leakage possible)."""
    df = clean(real_raw).head(200)
    full = add_features(df)
    for i in (0, 57, 199):
        single = add_features(df.iloc[[i]])
        pd.testing.assert_series_equal(full.iloc[i], single.iloc[0], check_names=False)


def test_add_features_does_not_modify_input(sample_raw):
    cleaned = clean(sample_raw); before = cleaned.copy(deep=True)
    add_features(cleaned)
    pd.testing.assert_frame_equal(cleaned, before)


def test_feature_columns_groups():
    num0, cat0 = feature_columns(None)
    num1, cat1 = feature_columns(["lifecycle"])
    assert "tenure_group" in cat1 and "tenure_group" not in cat0
    assert "is_new_customer" in num1
    assert set(num0) <= set(num1)
    with pytest.raises(KeyError):
        feature_columns(["not_a_group"])
    assert set(feature_columns(list(ENGINEERED_GROUPS))[0]) >= set(num1)


def test_pinned_levels_are_identical_for_train_and_new_rows(real_raw):
    df = add_features(clean(real_raw)); num, cat = feature_columns(["lifecycle"])
    levels = categorical_levels(df, cat)
    full = to_native_frame(df, num, cat, "lightgbm", levels)
    one = to_native_frame(df.iloc[[3]], num, cat, "lightgbm", levels)
    for c in cat:
        assert list(full[c].cat.categories) == list(one[c].cat.categories) == levels[c]
    assert to_native_frame(df.iloc[:5], num, cat, "catboost")[cat[0]].dtype == object or \
        str(to_native_frame(df.iloc[:5], num, cat, "catboost")[cat[0]].dtype) in ("str", "string")


def test_linear_encoder_ignores_unseen_categories(real_raw):
    df = add_features(clean(real_raw)); num, cat = feature_columns(["lifecycle"])
    enc = make_linear_encoder(num, cat).fit(df)
    odd = df.head(2).copy(); odd.loc[odd.index[0], "Contract"] = "Brand new contract"
    out = enc.transform(odd)                                      # must not raise
    assert out.shape[0] == 2 and not out.isna().any().any()
    assert not np.isinf(out.to_numpy()).any()
