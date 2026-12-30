"""Validation (pandera), cleaning and splitting."""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pytest

from src.data_preprocessing import clean, data_quality_report, split_data, summarise_failures, validate, validate_raw
from src.feature_engineering import add_features


# ----------------------------- cleaning ---------------------------------------------------------------- #
def test_clean_encodes_target_and_imputes(sample_raw):
    cleaned = clean(sample_raw)
    assert cleaned["Churn"].tolist() == [0, 1]
    # tenure == 0 and TotalCharges missing -> imputed as ONE billing month, i.e. == MonthlyCharges (not 0)
    assert cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].iloc[0] == 70.35
    assert cleaned["TotalCharges"].isna().sum() == 0


def test_clean_keeps_every_row_and_does_not_mutate_input(sample_raw):
    before = sample_raw.copy(deep=True)
    out = clean(sample_raw)
    assert len(out) == len(sample_raw)
    pd.testing.assert_frame_equal(sample_raw, before)


def test_clean_handles_kaggle_style_blank_strings(sample_raw):
    sample_raw["TotalCharges"] = [" ", "70.35"]            # original Kaggle file uses blanks, not NaN
    out = clean(sample_raw)
    assert out["TotalCharges"].tolist() == [29.85, 70.35]   # 1 month * 29.85 ; given value kept


def test_add_features_creates_expected_columns(sample_raw):
    featured = add_features(clean(sample_raw))
    assert {"AvgChargesPerMonth", "n_addons", "n_protection", "charge_per_service", "is_autopay",
            "is_new_customer", "tenure_group", "is_mtm", "mtm_fiber"} <= set(featured.columns)


def test_post_clean_invariants_reject_bad_frames(sample_raw):
    cleaned = clean(sample_raw)
    validate(cleaned)                                      # passes
    cleaned.loc[0, "customerID"] = cleaned.loc[1, "customerID"]
    with pytest.raises(AssertionError):
        validate(cleaned)


# ----------------------------- raw schema ------------------------------------------------------------- #
def test_real_data_passes_schema(real_raw):
    out = validate_raw(real_raw)
    assert out.shape == real_raw.shape


def test_valid_sample_passes_schema(valid_raw):
    assert len(validate_raw(valid_raw)) == 2


def test_tiny_frame_with_missing_total_charges_trips_the_quality_gate(sample_raw):
    # 1 of 2 rows missing = 50% > 1% limit: the gate is doing its job (this is why validation tests use `valid_raw`)
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(sample_raw)


def test_addon_domain_is_enforced(valid_raw):
    valid_raw.loc[0, "OnlineBackup"] = "MAYBE"            # add-on columns must have a closed value domain too
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_raw(valid_raw)
    assert "MAYBE" in exc.value.failure_cases["failure_case"].astype(str).tolist()


@pytest.mark.parametrize("edit, rule_fragment", [
    ({"PhoneService": "No", "MultipleLines": "Yes"}, "PhoneService='No' requires"),                       # forward direction
    ({"PhoneService": "Yes", "MultipleLines": "No phone service"}, "PhoneService='Yes' forbids"),          # reverse direction
    ({"InternetService": "No", "TechSupport": "Yes"}, "InternetService='No' requires TechSupport"),        # forward
    ({"InternetService": "DSL", "TechSupport": "No internet service"}, "forbids TechSupport"),             # reverse
])
def test_cross_column_rules_work_in_both_directions(valid_raw, edit, rule_fragment):
    for col, val in edit.items():
        valid_raw.loc[0, col] = val
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_raw(valid_raw)
    summary = summarise_failures(exc.value.failure_cases)
    assert any(rule_fragment in r for r in summary["rule"]), summary
    assert summary.loc[summary["rule"].str.contains(rule_fragment, regex=False), "example_rows"].iloc[0] == [0]


def test_lazy_validation_reports_all_problems_and_names_the_rows(real_raw):
    bad = real_raw.head(300).copy()
    bad.loc[0, "OnlineBackup"] = "MAYBE"
    bad.loc[1, ["PhoneService", "MultipleLines"]] = ["Yes", "No phone service"]
    bad.loc[2, ["InternetService", "TechSupport"]] = ["DSL", "No internet service"]
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_raw(bad)
    fc = exc.value.failure_cases
    assert set(fc["index"].dropna().astype(int)) == {0, 1, 2}          # all three rows found in ONE pass
    assert len(summarise_failures(fc)) >= 3


@pytest.mark.parametrize("col, bad_value", [("tenure", 99), ("tenure", -1), ("MonthlyCharges", 0.0),
                                            ("MonthlyCharges", 500.0), ("SeniorCitizen", 2), ("Churn", "Maybe"),
                                            ("Contract", "Weekly"), ("gender", "Other")])
def test_range_and_domain_violations_are_caught(valid_raw, col, bad_value):
    valid_raw.loc[0, col] = bad_value
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(valid_raw)


def test_duplicate_customer_ids_are_caught(valid_raw):
    valid_raw.loc[1, "customerID"] = valid_raw.loc[0, "customerID"]
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(valid_raw)


def test_missing_total_charges_quality_gate(real_raw):
    gate = real_raw.copy()
    gate.loc[gate.sample(400, random_state=0).index, "TotalCharges"] = None       # 2% > 1% limit in config.yaml
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_raw(gate)
    assert "total_charges_missing_rate" in " ".join(exc.value.failure_cases["check"].astype(str)) or \
        "TotalCharges is missing" in " ".join(exc.value.failure_cases["check"].astype(str))


# ----------------------------- split & report ---------------------------------------------------------- #
def test_split_is_stratified_disjoint_and_deterministic(real_raw):
    df = clean(real_raw)
    tr, te = split_data(df)
    assert len(tr) + len(te) == len(df) and len(te) == 4000
    assert set(tr["customerID"]).isdisjoint(te["customerID"])
    assert abs(tr["Churn"].mean() - te["Churn"].mean()) < 0.002          # stratification
    tr2, te2 = split_data(df)
    pd.testing.assert_frame_equal(te, te2)


def test_quality_report_matches_known_facts(real_raw):
    rep = data_quality_report(real_raw, clean(real_raw))
    assert rep["rows"] == 20000 and rep["total_charges_missing"] == 35
    assert rep["monthly_charges_cap_value"] == 118.75 and rep["monthly_charges_at_cap"] == 7925


# ----------------------------- data-quality scorecard -------------------------------------------------- #
def test_scorecard_on_real_data_has_expected_statuses(real_raw):
    from src.data_preprocessing import quality_scorecard
    sc = quality_scorecard(real_raw).set_index("check")
    assert set(sc["dimension"]) >= {"Completeness", "Uniqueness", "Validity + Consistency", "Accuracy (plausibility)", "Timeliness"}
    assert sc.loc["Missing TotalCharges (%)", "status"] == "WARN" and sc.loc["Missing TotalCharges (%)", "value"] == pytest.approx(0.175)
    assert sc.loc["Duplicate customerID", "status"] == "PASS"
    cap_row = sc[sc.index.str.startswith("Share of MonthlyCharges")].iloc[0]
    assert cap_row["status"] == "WARN" and 39 < cap_row["value"] < 40          # the clipping at 118.75
    assert sc[sc.index.str.startswith("Snapshot date")]["status"].iloc[0] == "N/A"
    assert not (sc["status"] == "FAIL").any()


def test_scorecard_flags_injected_defects(real_raw):
    from src.data_preprocessing import quality_scorecard
    bad = real_raw.head(300).copy()
    bad.loc[0, "OnlineBackup"] = "MAYBE"; bad.loc[5, "customerID"] = bad.loc[6, "customerID"]
    bad.loc[10, "TotalCharges"] = 5000.0                                                # inconsistent with tenure x charge
    sc = quality_scorecard(bad).set_index("check")
    assert sc.loc["Duplicate customerID", "status"] == "FAIL"
    assert sc[sc.index.str.startswith("Rows breaking any schema rule")]["status"].iloc[0] == "FAIL"
    assert sc[sc.index.str.startswith("TotalCharges vs")]["value"].iloc[0] >= 1
