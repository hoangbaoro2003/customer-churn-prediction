"""A/B-test and uplift utilities, validated against independent references."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.experiments import (TLearner, balance_table, minimum_detectable_effect, qini_coefficient, qini_curve,
                             sample_size_two_proportions, simulate_randomized_outcomes, srm_check, two_proportion_test)


# ------------------------------- design ------------------------------------------------------------- #
def test_sample_size_matches_textbook_value():
    # classic worked example: 10% -> 12%, alpha .05 two-sided, power .80  ->  ~3,841 per arm
    assert 3800 <= sample_size_two_proportions(0.10, 0.12) <= 3880


def test_sample_size_scaling_laws():
    base = sample_size_two_proportions(0.40, 0.35)
    assert sample_size_two_proportions(0.40, 0.375) > 3 * base          # half the effect -> ~4x the sample
    assert sample_size_two_proportions(0.40, 0.35, power=0.9) > base
    assert sample_size_two_proportions(0.40, 0.35, alpha=0.01) > base
    assert sample_size_two_proportions(0.40, 0.35, two_sided=False) < base
    assert sample_size_two_proportions(0.40, 0.35) == sample_size_two_proportions(0.35, 0.40)    # symmetric in the pair


def test_sample_size_rejects_nonsense():
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.4, 0.4)
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.0, 0.1)


def test_mde_round_trips_with_sample_size():
    n = sample_size_two_proportions(0.40, 0.35)
    assert minimum_detectable_effect(0.40, n) == pytest.approx(0.05, abs=0.002)


# ------------------------------- analysis ----------------------------------------------------------- #
def test_z_test_equals_uncorrected_chi_square_and_scipy_reference():
    x1, n1, x0, n0 = 320, 1000, 380, 1000
    r = two_proportion_test(x1, n1, x0, n0)
    chi2, p, _, _ = stats.chi2_contingency([[x1, n1 - x1], [x0, n0 - x0]], correction=False)
    assert r.p_value == pytest.approx(p, rel=1e-9) and r.z ** 2 == pytest.approx(chi2, rel=1e-9)
    assert r.diff == pytest.approx(-0.06) and r.relative_lift == pytest.approx(-0.06 / 0.38)
    assert r.ci_low < r.diff < r.ci_high and r.ci_high < 0                      # clearly significant reduction


def test_null_result_has_large_p_and_ci_covering_zero():
    r = two_proportion_test(300, 1000, 303, 1000)
    assert r.p_value > 0.5 and r.ci_low < 0 < r.ci_high


def test_srm_detects_a_broken_split_but_not_a_healthy_one():
    assert not srm_check(5040, 4960)["srm_detected"]
    assert srm_check(5400, 4600)["srm_detected"]
    assert srm_check(3000, 7000, expected_treat_share=0.3)["srm_detected"] is False


def test_balance_table_smd_is_small_under_randomisation():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"treat": rng.integers(0, 2, 5000), "tenure": rng.integers(0, 72, 5000), "monthly": rng.normal(80, 20, 5000)})
    assert balance_table(df, "treat", ["tenure", "monthly"])["smd"].abs().max() < 0.1


# ------------------------------- statistical properties by simulation ------------------------------------ #
def _run_experiments(p_ctrl, p_treat, n, reps, seed):
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(reps):
        c = rng.binomial(n, p_ctrl); t = rng.binomial(n, p_treat)
        hits += two_proportion_test(t, n, c, n).p_value < 0.05
    return hits / reps


def test_type_one_error_is_about_five_percent_under_the_null():
    assert 0.03 <= _run_experiments(0.40, 0.40, 800, 1500, seed=1) <= 0.07


def test_empirical_power_matches_the_sample_size_calculator():
    n = sample_size_two_proportions(0.40, 0.35, power=0.80)
    assert 0.76 <= _run_experiments(0.40, 0.35, n, 1500, seed=2) <= 0.84


# ------------------------------- simulation + uplift -------------------------------------------------- #
def test_simulated_outcomes_respect_planted_effects_and_coupling():
    n = 40000; p0 = np.full(n, 0.4); tau = np.where(np.arange(n) < n // 2, -0.15, 0.0)
    s = simulate_randomized_outcomes(p0, tau, seed=3)
    assert abs(s["treat"].mean() - 0.5) < 0.01
    assert (s["churn_if_treated"] <= s["churn_if_control"])[: n // 2].all()           # monotone coupling: help never hurts here
    first = s.iloc[: n // 2]
    est = first.loc[first.treat == 1, "churn"].mean() - first.loc[first.treat == 0, "churn"].mean()
    assert est == pytest.approx(-0.15, abs=0.02)                                       # randomised contrast recovers the planted effect
    assert s["tau_true"].iloc[: n // 2].mean() == pytest.approx(-0.15, abs=1e-9)


def test_qini_prefers_true_uplift_ordering_to_random_and_to_reverse():
    n = 20000; rng = np.random.default_rng(4)
    p0 = np.full(n, 0.4); tau = np.where(rng.uniform(size=n) < 0.3, -0.25, 0.0)
    s = simulate_randomized_outcomes(p0, tau, seed=5)
    retained = 1 - s["churn"].to_numpy(); treat = s["treat"].to_numpy()
    best = qini_coefficient(qini_curve(retained, treat, -s["tau_true"].to_numpy() + 1e-9 * rng.uniform(size=n)))
    rand = qini_coefficient(qini_curve(retained, treat, rng.uniform(size=n)))
    worst = qini_coefficient(qini_curve(retained, treat, s["tau_true"].to_numpy() + 1e-9 * rng.uniform(size=n)))
    assert best > 0 and best > rand + 100 and worst < rand - 100 and abs(rand) < 0.25 * best


def test_t_learner_ranks_persuadables_above_sleeping_dogs():
    from sklearn.linear_model import LogisticRegression
    n = 30000; rng = np.random.default_rng(6)
    x = rng.normal(size=n); X = pd.DataFrame({"x": x})
    p0 = np.full(n, 0.4); tau = np.where(x > 0.5, -0.25, np.where(x < -0.5, 0.15, 0.0))     # persuadables / sleeping dogs / sure-ish
    s = simulate_randomized_outcomes(p0, tau, seed=7)
    tl = TLearner(lambda: LogisticRegression(C=1e3)).fit(X, s["churn"].to_numpy(), s["treat"].to_numpy())
    up = tl.predict_uplift(X)
    assert up[x > 1.0].mean() > 0.05 and up[x < -1.0].mean() < -0.02 and np.corrcoef(up, -tau)[0, 1] > 0.6
