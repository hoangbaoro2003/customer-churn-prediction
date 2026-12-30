"""The SQL layer: join semantics, pitfalls, and equivalence with the Python pipeline."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src import sql_demo as S
from src.data_preprocessing import clean, validate_raw


@pytest.fixture(scope="module")
def env(real_raw):
    raw = validate_raw(real_raw)                       # normalised, TotalCharges still NaN for 35 rows
    con = duckdb.connect()
    info = S.build_oltp(con, raw)
    S.build_warehouse(con)
    return con, raw, info


def q(con, sql):
    return S.run_query(con, sql)


# ----------------------------- join semantics ------------------------------------------------------- #
def test_row_counts_match_pandas_merge_for_every_join_type(env):
    con, raw, info = env
    cust = raw[["customerID"]]; feed = q(con, "SELECT customerID, MonthlyCharges FROM billing_feed")
    for sql_name, how in [("INNER JOIN", "inner"), ("LEFT JOIN", "left"), ("RIGHT JOIN", "right"), ("FULL OUTER JOIN", "outer")]:
        assert len(q(con, S.JOIN_QUERIES[sql_name])) == len(cust.merge(feed, on="customerID", how=how)), sql_name


def test_known_cardinalities_and_set_identities(env):
    con, raw, info = env
    n_c, n_unb, n_orph = len(raw), len(info["unbilled"]), len(info["orphans"])
    inner = len(q(con, S.JOIN_QUERIES["INNER JOIN"])); left = len(q(con, S.JOIN_QUERIES["LEFT JOIN"]))
    right = len(q(con, S.JOIN_QUERIES["RIGHT JOIN"])); full = len(q(con, S.JOIN_QUERIES["FULL OUTER JOIN"]))
    assert (inner, left, right, full) == (n_c - n_unb, n_c, n_c - n_unb + n_orph, n_c + n_orph)
    assert full == left + right - inner                                          # inclusion-exclusion
    anti_l = q(con, S.JOIN_QUERIES["ANTI: customers without a bill (LEFT + IS NULL)"])
    assert sorted(anti_l["customer_id"]) == info["unbilled"] and len(anti_l) == left - inner
    anti_r = q(con, S.JOIN_QUERIES["ANTI: orphan bills without a customer (RIGHT + IS NULL)"])
    assert sorted(anti_r["billing_id"]) == info["orphans"]
    not_exists = q(con, S.JOIN_QUERIES["ANTI via NOT EXISTS (same as above, often faster/safer)"])
    assert sorted(not_exists["customer_id"]) == info["unbilled"]


def test_right_join_is_a_left_join_with_tables_swapped(env):
    con, *_ = env
    a = q(con, S.JOIN_QUERIES["RIGHT JOIN"]).sort_values(["billing_id", "customer_id"], na_position="last").reset_index(drop=True)
    b = q(con, S.RIGHT_AS_SWAPPED_LEFT).sort_values(["billing_id", "customer_id"], na_position="last").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_null_keys_never_match():
    con = duckdb.connect()
    con.execute("CREATE TABLE a AS SELECT * FROM (VALUES (1), (NULL)) t(k)")
    con.execute("CREATE TABLE b AS SELECT * FROM (VALUES (1), (NULL)) t(k)")
    assert con.execute("SELECT COUNT(*) FROM a JOIN b ON a.k = b.k").fetchone()[0] == 1       # NULL = NULL is not true
    assert con.execute("SELECT COUNT(*) FROM a FULL JOIN b ON a.k = b.k").fetchone()[0] == 3


# ----------------------------- pitfalls ------------------------------------------------------------ #
def test_where_filter_on_right_table_turns_left_join_into_inner(env):
    con, raw, info = env
    p = S.PITFALL_QUERIES
    in_where = q(con, p["LEFT JOIN + WHERE on right table (becomes INNER)"]).iloc[0, 0]
    in_on = q(con, p["LEFT JOIN + same filter in ON (stays LEFT)"]).iloc[0, 0]
    assert in_where == len(raw) - len(info["unbilled"]) and in_on == len(raw)


def test_fan_out_inflates_sums_and_distinct_subquery_fixes_it(env):
    con, raw, info = env
    p = S.PITFALL_QUERIES
    wrong = q(con, p["Fan-out: SUM(MonthlyCharges) after joining a 1-to-many table (WRONG)"]).iloc[0, 0]
    right = q(con, p["Fan-out fixed: aggregate the many-side first (RIGHT)"]).iloc[0, 0]
    has_ticket = set(q(con, "SELECT DISTINCT customerID FROM support_tickets")["customerID"])
    assert right == pytest.approx(raw.loc[raw.customerID.isin(has_ticket), "MonthlyCharges"].sum())
    assert wrong > right * 1.3                                                      # tickets repeat the billing row


def test_count_star_vs_count_column_with_nulls(env):
    con, raw, _ = env
    r = q(con, S.PITFALL_QUERIES["COUNT(*) vs COUNT(TotalCharges) vs COUNT(DISTINCT customerID)"]).iloc[0]
    assert (r.count_star, r.count_col, r.count_distinct_id) == (len(raw), len(raw) - 35, len(raw))


# ----------------------------- SQL ETL == Python ETL ---------------------------------------------------- #
def test_sql_etl_reproduces_the_python_cleaning_exactly(env, real_raw):
    con, *_ = env
    py = clean(real_raw).set_index("customerID")
    sql = q(con, "SELECT * FROM fact_customer").set_index("customer_id").loc[py.index]
    np.testing.assert_allclose(sql["total_charges"].to_numpy(), py["TotalCharges"].to_numpy(), atol=0.011)
    assert (sql["churned"].to_numpy() == py["Churn"].to_numpy()).all()
    assert len(sql) == len(py) == 20000 and sql["total_charges"].notna().all()


def test_star_schema_gives_the_same_answer_as_the_flat_table_and_pandas(env, real_raw):
    con, *_ = env
    star = q(con, S.ANALYTIC_QUERIES["Churn and lost MRR by contract (star join)"]).set_index("contract")
    py = clean(real_raw).groupby("Contract").agg(churn=("Churn", "mean"), n=("Churn", "size"))
    for contract in py.index:
        assert star.loc[contract, "customers"] == py.loc[contract, "n"]
        assert star.loc[contract, "churn_pct"] == pytest.approx(py.loc[contract, "churn"] * 100, abs=0.051)
    assert star.index[0] == "Month-to-month"                                       # sorted by churn desc
    assert len(q(con, "SELECT * FROM fact_customer_star")) == 20000                # no rows lost/duplicated by the dimension joins


def test_pareto_window_query_is_monotone_and_ends_at_100(env):
    con, *_ = env
    p = q(con, S.ANALYTIC_QUERIES["Pareto of lost MRR by contract x internet (CTE + window functions)"])
    assert p["cumulative_pct"].is_monotonic_increasing and p["cumulative_pct"].iloc[-1] == pytest.approx(100, abs=0.2)
    assert p["share_pct"].sum() == pytest.approx(100, abs=0.5) and p["rnk"].iloc[0] == 1


def test_every_documented_query_runs_and_the_sql_file_exports(env, tmp_path):
    con, *_ = env
    for name, sql in S.ANALYTIC_QUERIES.items():
        assert len(q(con, sql)) > 0, name
    path = S.export_sql_file(tmp_path / "cookbook.sql")
    text = path.read_text(encoding="utf-8")
    assert "LEFT JOIN" in text and "FULL OUTER JOIN" in text and text.count("-- =====") >= 15


def test_fact_build_keeps_customers_whose_side_table_rows_are_missing():
    """Why the ETL uses LEFT JOIN: a customer without a services / billing / label row must not silently vanish."""
    con = duckdb.connect()
    con.execute("""CREATE TABLE customers AS SELECT * FROM (VALUES
        ('A', 'Male', 0, 'No', 'No', 5,  'Month-to-month', 'Yes', 'Mailed check'),
        ('B', 'Female', 0, 'No', 'No', 0, 'One year',       'No',  'Mailed check'),
        ('C', 'Male', 1, 'Yes', 'No', 20, 'Two year',        'No',  'Mailed check'))
        t(customerID, gender, SeniorCitizen, Partner, Dependents, tenure, Contract, PaperlessBilling, PaymentMethod)""")
    cols = ", ".join(f"'x' AS {c}" for c in S.SERVICE_COLS)
    con.execute(f"CREATE TABLE services AS SELECT 'A' AS customerID, {cols}")                  # B and C have no services row
    con.execute("CREATE TABLE billing AS SELECT * FROM (VALUES ('A', 50.0, 250.0), ('B', 70.0, NULL)) t(customerID, MonthlyCharges, TotalCharges)")
    con.execute("CREATE TABLE churn_labels AS SELECT * FROM (VALUES ('A','Yes'), ('B','No'), ('C','No')) t(customerID, Churn)")
    con.execute(S.FACT_CUSTOMER_SQL)
    f = con.execute("SELECT * FROM fact_customer ORDER BY customer_id").df().set_index("customer_id")
    assert list(f.index) == ["A", "B", "C"]                                      # nobody lost
    assert f.loc["B", "total_charges"] == 70.0                                   # tenure 0 -> one billing month
    assert pd.isna(f.loc["C", "monthly_charges"]) and f.loc["A", "churned"] == 1
