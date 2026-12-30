"""A/B testing and uplift utilities (used by notebook 07 and the dashboard's experiment planner).

Everything here is standard frequentist machinery written out explicitly so it is easy to read and explain:

* ``sample_size_two_proportions``  - customers per arm for a given baseline, effect, alpha and power
* ``minimum_detectable_effect``    - the smallest absolute change a given sample can detect
* ``two_proportion_test``          - z-test + confidence interval + relative lift
* ``srm_check``                    - sample-ratio-mismatch test (is the randomisation healthy?)
* ``simulate_randomized_outcomes`` - potential-outcome simulation with KNOWN effects (for validating methods only)
* ``qini_curve`` / ``TLearner``    - uplift evaluation and the simplest uplift model

IMPORTANT: the simulation helpers plant a treatment effect by construction. They demonstrate that a method recovers
planted effects; they are NOT evidence about how real customers respond to real offers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Design: sample size and minimum detectable effect
# --------------------------------------------------------------------------- #
def sample_size_two_proportions(p_control: float, p_treatment: float, alpha: float = 0.05, power: float = 0.80,
                                two_sided: bool = True) -> int:
    """Customers needed PER ARM to detect p_control -> p_treatment with a two-proportion z-test."""
    if not (0 < p_control < 1 and 0 < p_treatment < 1):
        raise ValueError("proportions must be in (0, 1)")
    if p_control == p_treatment:
        raise ValueError("effect size must be non-zero")
    z_a = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_b = stats.norm.ppf(power)
    p_bar = (p_control + p_treatment) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p_control * (1 - p_control) + p_treatment * (1 - p_treatment))) ** 2
    return int(np.ceil(num / (p_control - p_treatment) ** 2))


def minimum_detectable_effect(p_control: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest absolute REDUCTION from ``p_control`` detectable with ``n_per_arm`` (found by bisection on the sample-size formula)."""
    lo, hi = 1e-6, p_control - 1e-6
    for _ in range(60):
        mid = (lo + hi) / 2
        if sample_size_two_proportions(p_control, p_control - mid, alpha, power) > n_per_arm:
            lo = mid
        else:
            hi = mid
    return float(hi)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ABResult:
    p_control: float
    p_treatment: float
    diff: float            # treatment - control (negative = churn went down)
    ci_low: float
    ci_high: float
    relative_lift: float   # diff / p_control
    z: float
    p_value: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def two_proportion_test(x_treat: int, n_treat: int, x_ctrl: int, n_ctrl: int, alpha: float = 0.05) -> ABResult:
    """Two-sided z-test for a difference in proportions (pooled SE for the test, unpooled SE for the interval)."""
    p1, p0 = x_treat / n_treat, x_ctrl / n_ctrl
    p_pool = (x_treat + x_ctrl) / (n_treat + n_ctrl)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_treat + 1 / n_ctrl))
    z = (p1 - p0) / se_pool if se_pool > 0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(z))))
    se = np.sqrt(p1 * (1 - p1) / n_treat + p0 * (1 - p0) / n_ctrl)
    zc = stats.norm.ppf(1 - alpha / 2)
    return ABResult(p0, p1, p1 - p0, p1 - p0 - zc * se, p1 - p0 + zc * se, (p1 - p0) / p0 if p0 > 0 else np.nan, float(z), p_value)


def srm_check(n_treat: int, n_ctrl: int, expected_treat_share: float = 0.5, alpha: float = 0.001) -> dict:
    """Sample-ratio-mismatch: chi-square goodness-of-fit of the observed split against the planned split.

    A tiny p-value means the assignment mechanism is broken (bugs, logging loss, selection) and the result must not be trusted,
    whatever the treatment effect looks like. A strict alpha (0.001) is the usual convention.
    """
    n = n_treat + n_ctrl
    exp = np.array([n * expected_treat_share, n * (1 - expected_treat_share)])
    chi2, p = stats.chisquare([n_treat, n_ctrl], exp)
    return {"observed_treat_share": n_treat / n, "chi2": float(chi2), "p_value": float(p), "srm_detected": bool(p < alpha)}


def balance_table(df: pd.DataFrame, treat_col: str, covariates: list[str]) -> pd.DataFrame:
    """Standardised mean difference per numeric covariate (|SMD| < 0.1 is the usual 'balanced' rule of thumb)."""
    t, c = df[df[treat_col] == 1], df[df[treat_col] == 0]
    rows = []
    for col in covariates:
        sd = np.sqrt((t[col].var() + c[col].var()) / 2)
        rows.append({"covariate": col, "mean_treat": t[col].mean(), "mean_control": c[col].mean(),
                     "smd": (t[col].mean() - c[col].mean()) / sd if sd > 0 else 0.0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Simulation with KNOWN effects (method validation only)
# --------------------------------------------------------------------------- #
def simulate_randomized_outcomes(p0: np.ndarray, tau: np.ndarray, treat_share: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Simulate a randomised experiment from potential outcomes.

    p0   : baseline churn probability of each customer if NOT treated
    tau  : planted change in churn probability if treated (negative = the offer helps, positive = backfires)
    Both potential outcomes share one uniform draw (monotone coupling), so y1 and y0 are consistent per customer.
    Returns columns: treat, churn (observed), churn_if_control, churn_if_treated, tau_true (the ground truth no real study has).
    """
    rng = np.random.default_rng(seed)
    p0 = np.asarray(p0, dtype=float); p1 = np.clip(p0 + np.asarray(tau, dtype=float), 0.0, 1.0)
    u = rng.uniform(size=len(p0))
    y0, y1 = (u < p0).astype(int), (u < p1).astype(int)
    treat = (rng.uniform(size=len(p0)) < treat_share).astype(int)
    return pd.DataFrame({"treat": treat, "churn": np.where(treat == 1, y1, y0), "churn_if_control": y0, "churn_if_treated": y1,
                         "tau_true": p1 - p0})


# --------------------------------------------------------------------------- #
# Uplift: Qini curve and a T-learner
# --------------------------------------------------------------------------- #
def qini_curve(retained: np.ndarray, treat: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Qini curve for a randomised experiment. ``retained`` = 1 - churn (the outcome we want to increase).

    Customers are ranked by ``score`` (higher = more persuadable). g(q) = Y1 - Y0 * N1/N0 over the top fraction q:
    the cumulative number of EXTRA customers retained thanks to treatment.
    """
    order = np.argsort(-np.asarray(score), kind="stable")
    r, t = np.asarray(retained)[order], np.asarray(treat)[order]
    y1, y0 = np.cumsum(r * t), np.cumsum(r * (1 - t))
    n1, n0 = np.cumsum(t), np.cumsum(1 - t)
    g = y1 - np.divide(y0 * n1, n0, out=np.zeros(len(r)), where=n0 > 0)
    q = np.arange(1, len(r) + 1) / len(r)
    return pd.DataFrame({"q": np.r_[0.0, q], "gain": np.r_[0.0, g]})


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and the random-targeting diagonal (in 'extra retained customers' units)."""
    q, g = curve["q"].to_numpy(), curve["gain"].to_numpy()
    return float(np.trapezoid(g - g[-1] * q, q))


class TLearner:
    """Two outcome models, one per arm; uplift = P(retained | treated, x) - P(retained | control, x)."""

    def __init__(self, make_model):
        self.make_model = make_model

    def fit(self, X: pd.DataFrame, churn: np.ndarray, treat: np.ndarray) -> "TLearner":
        churn, treat = np.asarray(churn), np.asarray(treat)
        self.m1_ = self.make_model().fit(X[treat == 1], churn[treat == 1])
        self.m0_ = self.make_model().fit(X[treat == 0], churn[treat == 0])
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Expected churn REDUCTION from treatment (positive = persuadable, negative = sleeping dog)."""
        return self.m0_.predict_proba(X)[:, 1] - self.m1_.predict_proba(X)[:, 1]
