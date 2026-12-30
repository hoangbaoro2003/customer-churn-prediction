"""Config, business-value maths, playbook helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import utils
from src.utils import (CONFIG, DEFAULT_ACTION, DRIVER_ACTIONS, RetentionAssumptions, best_k, customer_value, load_config,
                       recommended_action, recommended_actions, resolve_path, targeting_curve)

A = RetentionAssumptions()


# ---------------------------------- config ----------------------------------------- #
def test_config_loads_and_defaults_come_from_it():
    cfg = load_config()
    assert RetentionAssumptions().to_dict() == cfg["retention"]
    assert utils.RISK_TIER_EDGES == cfg["model"]["risk_tier_edges"] == [0.30, 0.45]
    assert utils.DATA_RAW.exists()


def test_load_config_returns_a_private_copy():
    cfg = load_config(); cfg["retention"]["save_rate"] = 0.99
    assert load_config()["retention"]["save_rate"] == CONFIG["retention"]["save_rate"] != 0.99


def test_resolve_path(tmp_path):
    assert resolve_path("data/raw") == utils.PROJECT_ROOT / "data" / "raw"
    assert resolve_path(tmp_path) == tmp_path                     # absolute paths untouched


# ---------------------------------- value maths ------------------------------------ #
def test_customer_value_matches_hand_calculation():
    # p=0.5, M=100, H=12, save=.2, d=.15, take=.4, cost=8
    gain = 0.5 * 0.2 * 100 * 12 * 0.85          # 102.0
    leak = 0.5 * 0.4 * 0.15 * 100 * 12          # 36.0
    assert customer_value(0.5, 100, A) == pytest.approx(-8 + gain - leak)


def test_customer_value_is_monotone_in_probability_and_price():
    p = np.linspace(0, 1, 11)
    v = customer_value(p, np.full(11, 100.0), A)
    assert np.all(np.diff(v) > 0)
    assert customer_value(0.6, 120, A) > customer_value(0.6, 60, A)


def test_break_even_probability_is_where_value_crosses_zero():
    m = 100.0
    # solve -c + p*g - (1-p)*l = 0 for p
    g = A.save_rate * m * A.horizon_months * (1 - A.discount_pct)
    l = A.nonchurner_take_rate * A.discount_pct * m * A.horizon_months
    p_star = (A.contact_cost + l) / (g + l)
    assert customer_value(p_star, m, A) == pytest.approx(0.0, abs=1e-9)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 2000
    p = rng.uniform(0.05, 0.8, n); y = (rng.uniform(size=n) < p).astype(int); m = rng.uniform(30, 118, n)
    return y, p, m


def test_targeting_curve_endpoints_and_monotone_recall(toy):
    y, p, m = toy
    c = targeting_curve(y, p, m, A)
    last = c.iloc[-1]
    assert last["n_contacted"] == len(y) and last["recall"] == pytest.approx(1.0)
    assert last["net_value"] == pytest.approx(customer_value(y, m, A).sum())      # contact everyone == sum of realised values
    assert last["net_value"] == pytest.approx(last["random_net_value"])
    assert np.all(np.diff(c["recall"]) >= 0)
    assert last["lift"] == pytest.approx(1.0)


def test_good_ranking_beats_random_and_oracle_beats_model(toy):
    y, p, m = toy
    model = targeting_curve(y, p, m, A); oracle = targeting_curve(y, y + 1e-3 * p, m, A); rnd = targeting_curve(y, np.random.default_rng(1).uniform(size=len(y)), m, A)
    assert best_k(model)["net_value"] > best_k(rnd)["net_value"]
    assert best_k(oracle)["net_value"] >= best_k(model)["net_value"]
    assert model.loc[model.k.sub(0.2).abs().idxmin(), "lift"] > 1.0


def test_best_k_returns_the_argmax(toy):
    y, p, m = toy
    c = targeting_curve(y, p, m, A)
    assert best_k(c)["net_value"] == c["net_value"].max()


def test_higher_save_rate_never_lowers_the_optimal_coverage(toy):
    y, p, m = toy
    ks = [best_k(targeting_curve(y, p, m, RetentionAssumptions(save_rate=s)))["k"] for s in (0.05, 0.1, 0.2, 0.4)]
    assert ks == sorted(ks)


# ---------------------------------- playbook helpers -------------------------------- #
def test_recommended_actions_are_distinct_limited_and_skip_unactionable():
    acts = recommended_actions(["TotalCharges", "Contract", "tenure", "PaymentMethod"], n=2)
    assert acts == [DRIVER_ACTIONS["Contract"], DRIVER_ACTIONS["tenure"]]       # TotalCharges has no action -> skipped
    assert recommended_actions(["Partner", "Dependents"], n=2) == [DRIVER_ACTIONS["Partner"]]   # same text de-duplicated
    assert recommended_actions([], n=2) == [DEFAULT_ACTION]
    assert recommended_actions(["gender"]) == [DEFAULT_ACTION]
    assert recommended_action(["Contract", "tenure"]) == DRIVER_ACTIONS["Contract"]
