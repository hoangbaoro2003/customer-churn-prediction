"""Leakage-safe preprocessing for models that need numeric, scaled input (Logistic Regression and friends).

``ChurnPreprocessor`` is a scikit-learn transformer, so it can sit INSIDE a Pipeline: cross-validation then re-fits it on the
training part of every fold, and nothing it learns ever comes from a validation fold or from the test set.

Steps (all statistics are learned in ``fit`` from the data it is given, and only applied in ``transform``)
    1. Missing values   median (numeric) / mode (categorical). Learned for EVERY column, so a blank that first appears when
                        scoring a new customer is still handled. On the cleaned training data nothing is missing: TotalCharges is
                        filled earlier, in the ETL, with a business rule that is far more accurate than a median (notebook 01).
    2. Outliers         optional IQR clipping, OFF by default. Measured on this data (notebook 03): it never touches tenure or
                        TotalCharges, and on MonthlyCharges it only alters 340 legitimate customers on the cheapest plan,
                        because the real issue is censoring at the top (a price cap), not outliers.
    3. Encoding         one-hot, ``handle_unknown="ignore"`` (unseen categories become all zeros), binary columns use one column.
    4. Scaling          StandardScaler on numeric columns.
    5. Class balance    not done here on purpose: class weights / resampling distort probabilities (notebook 03). The imbalance is
                        handled when choosing the decision cutoff.

Tree models (XGBoost, LightGBM, CatBoost) do not use this class: they get native categorical columns (see ``feature_engineering``).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class ChurnPreprocessor(BaseEstimator, TransformerMixin):
    """Impute -> (optional) clip -> one-hot + scale. Output is a DataFrame with named columns (numeric first, then dummies)."""

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        impute: bool = True,
        clip_cols: tuple[str, ...] | list[str] = (),
        iqr_k: float = 1.5,
        scale: bool = True,
    ):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.impute = impute
        self.clip_cols = clip_cols
        self.iqr_k = iqr_k
        self.scale = scale

    # ---------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y=None) -> "ChurnPreprocessor":
        X = X[list(self.numeric_cols) + list(self.categorical_cols)].copy()

        self.impute_values_: dict[str, float | str] = {}
        if self.impute:
            for c in self.numeric_cols:
                self.impute_values_[c] = float(X[c].median())
            for c in self.categorical_cols:
                mode = X[c].mode(dropna=True)
                self.impute_values_[c] = mode.iloc[0] if len(mode) else "Unknown"
            X = self._impute(X)

        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        for c in self.clip_cols:
            q1, q3 = X[c].quantile(0.25), X[c].quantile(0.75)
            iqr = q3 - q1
            self.clip_bounds_[c] = (float(q1 - self.iqr_k * iqr), float(q3 + self.iqr_k * iqr))
        X = self._clip(X)

        transformers = []
        if len(self.numeric_cols):
            transformers.append(("num", StandardScaler() if self.scale else "passthrough", list(self.numeric_cols)))
        if len(self.categorical_cols):
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                                 list(self.categorical_cols)))
        self.encoder_ = ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")
        self.encoder_.fit(X)
        self.feature_names_out_ = list(self.encoder_.get_feature_names_out())
        return self

    # ---------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "encoder_"):
            raise RuntimeError("ChurnPreprocessor is not fitted yet; call fit() first.")
        X = X[list(self.numeric_cols) + list(self.categorical_cols)].copy()
        return self.encoder_.transform(self._clip(self._impute(X)))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    # ------------------------------------------------------------ helpers
    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        for c, v in getattr(self, "impute_values_", {}).items():
            if X[c].isna().any():
                X[c] = X[c].fillna(v)
        return X

    def _clip(self, X: pd.DataFrame) -> pd.DataFrame:
        for c, (lo, hi) in getattr(self, "clip_bounds_", {}).items():
            X[c] = X[c].clip(lo, hi)
        return X
