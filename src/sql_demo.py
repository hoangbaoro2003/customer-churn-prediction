"""SQL layer (DuckDB): an OLTP-style operational schema, join demonstrations and a star-schema analytical mart.

Used by notebook 06 and by the unit tests, so the SQL shown in the notebook is the SQL that is tested.

Three layers, mirroring a real company:
    1. OLTP (operational, normalised)   customers / services / billing / churn_labels
       + two deliberately imperfect feeds for teaching joins:
         billing_feed     = billing minus some customers (not yet billed) plus orphan rows (accounts that no longer exist)
         support_tickets  = SYNTHETIC one-to-many table (to demonstrate join fan-out)
    2. ETL                              build_fact_customer(): joins + the same TotalCharges rule as the Python pipeline
    3. Analytical mart (star schema)    fact_customer + dim_contract / dim_internet / dim_payment

The imperfections (unbilled customers, orphan bills, synthetic tickets) are injected for teaching and are labelled as such.
The analytical results do NOT depend on them.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SERVICE_COLS = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]


# --------------------------------------------------------------------------- #
# 1. OLTP schema
# --------------------------------------------------------------------------- #
def build_oltp(con: duckdb.DuckDBPyConnection, raw: pd.DataFrame, n_unbilled: int = 150, n_orphans: int = 40,
               seed: int = 0) -> dict:
    """Create the operational tables from the (validated, un-imputed) raw frame. Returns the injected-defect bookkeeping."""
    rng = np.random.default_rng(seed)
    con.register("_raw", raw)
    con.execute("""
        CREATE OR REPLACE TABLE customers AS
        SELECT customerID, gender, SeniorCitizen, Partner, Dependents, tenure, Contract, PaperlessBilling, PaymentMethod FROM _raw""")
    con.execute(f"CREATE OR REPLACE TABLE services AS SELECT customerID, {', '.join(SERVICE_COLS)} FROM _raw")
    con.execute("CREATE OR REPLACE TABLE billing AS SELECT customerID, MonthlyCharges, TotalCharges FROM _raw")
    con.execute("CREATE OR REPLACE TABLE churn_labels AS SELECT customerID, Churn FROM _raw")

    ids = raw["customerID"].to_numpy()
    unbilled = set(rng.choice(ids, size=n_unbilled, replace=False))
    feed = raw.loc[~raw["customerID"].isin(unbilled), ["customerID", "MonthlyCharges", "TotalCharges"]].copy()
    orphans = pd.DataFrame({"customerID": [f"ORPH-{i:04d}" for i in range(n_orphans)],
                            "MonthlyCharges": rng.uniform(20, 110, n_orphans).round(2), "TotalCharges": np.nan})
    con.register("_feed", pd.concat([feed, orphans], ignore_index=True))
    con.execute("CREATE OR REPLACE TABLE billing_feed AS SELECT * FROM _feed")

    tickets = []                                                    # SYNTHETIC: ~30% of customers have 1-3 tickets
    for cid in ids[rng.uniform(size=len(ids)) < 0.30]:
        for k in range(int(rng.integers(1, 4))):
            tickets.append((cid, f"T-{len(tickets):06d}"))
    con.register("_tickets", pd.DataFrame(tickets, columns=["customerID", "ticket_id"]))
    con.execute("CREATE OR REPLACE TABLE support_tickets AS SELECT * FROM _tickets")
    return {"unbilled": sorted(unbilled), "orphans": orphans["customerID"].tolist(), "n_tickets": len(tickets)}


# --------------------------------------------------------------------------- #
# 2. Join demonstrations (all return one row per joined pair, with both keys visible)
# --------------------------------------------------------------------------- #
_SEL = "SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges"
JOIN_QUERIES: dict[str, str] = {
    "INNER JOIN":      f"{_SEL} FROM customers c INNER JOIN billing_feed b ON c.customerID = b.customerID",
    "LEFT JOIN":       f"{_SEL} FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID",
    "RIGHT JOIN":      f"{_SEL} FROM customers c RIGHT JOIN billing_feed b ON c.customerID = b.customerID",
    "FULL OUTER JOIN": f"{_SEL} FROM customers c FULL OUTER JOIN billing_feed b ON c.customerID = b.customerID",
    # anti-joins: rows in one table with NO match in the other
    "ANTI: customers without a bill (LEFT + IS NULL)":
        f"{_SEL} FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID WHERE b.customerID IS NULL",
    "ANTI: orphan bills without a customer (RIGHT + IS NULL)":
        f"{_SEL} FROM customers c RIGHT JOIN billing_feed b ON c.customerID = b.customerID WHERE c.customerID IS NULL",
    "ANTI via NOT EXISTS (same as above, often faster/safer)":
        "SELECT c.customerID AS customer_id, NULL AS billing_id, NULL AS monthly_charges FROM customers c "
        "WHERE NOT EXISTS (SELECT 1 FROM billing_feed b WHERE b.customerID = c.customerID)",
}

# RIGHT JOIN is just LEFT JOIN with the tables swapped:
RIGHT_AS_SWAPPED_LEFT = f"{_SEL} FROM billing_feed b LEFT JOIN customers c ON c.customerID = b.customerID"

# Classic pitfalls ----------------------------------------------------------------------------------------------
PITFALL_QUERIES: dict[str, str] = {
    # a filter on the RIGHT table in WHERE silently turns a LEFT JOIN into an INNER JOIN
    "LEFT JOIN + WHERE on right table (becomes INNER)":
        "SELECT COUNT(*) AS n FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID WHERE b.MonthlyCharges > 0",
    "LEFT JOIN + same filter in ON (stays LEFT)":
        "SELECT COUNT(*) AS n FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID AND b.MonthlyCharges > 0",
    # join fan-out: one customer -> many tickets multiplies the billing row
    "Fan-out: SUM(MonthlyCharges) after joining a 1-to-many table (WRONG)":
        "SELECT SUM(b.MonthlyCharges) AS mrr FROM billing b JOIN support_tickets t ON b.customerID = t.customerID",
    "Fan-out fixed: aggregate the many-side first (RIGHT)":
        "SELECT SUM(b.MonthlyCharges) AS mrr FROM billing b JOIN (SELECT DISTINCT customerID FROM support_tickets) t ON b.customerID = t.customerID",
    # COUNT(*) vs COUNT(col) with NULLs
    "COUNT(*) vs COUNT(TotalCharges) vs COUNT(DISTINCT customerID)":
        "SELECT COUNT(*) AS count_star, COUNT(TotalCharges) AS count_col, COUNT(DISTINCT customerID) AS count_distinct_id FROM billing",
}


# --------------------------------------------------------------------------- #
# 3. ETL + star schema
# --------------------------------------------------------------------------- #
FACT_CUSTOMER_SQL = """
CREATE OR REPLACE TABLE fact_customer AS
SELECT  c.customerID                                   AS customer_id,
        c.tenure,
        c.SeniorCitizen                                AS senior_citizen,
        c.Partner                                      AS partner,
        c.Dependents                                   AS dependents,
        c.Contract                                     AS contract,
        c.PaymentMethod                                AS payment_method,
        s.InternetService                              AS internet_service,
        s.TechSupport                                  AS tech_support,
        s.OnlineSecurity                               AS online_security,
        b.MonthlyCharges                               AS monthly_charges,
        -- same rule as the Python pipeline: missing TotalCharges = max(tenure,1) x MonthlyCharges
        ROUND(COALESCE(b.TotalCharges, GREATEST(c.tenure, 1) * b.MonthlyCharges), 2) AS total_charges,
        CASE WHEN l.Churn = 'Yes' THEN 1 ELSE 0 END    AS churned
FROM customers c
LEFT JOIN services     s ON s.customerID = c.customerID     -- LEFT: never lose a customer because a side table lacks a row
LEFT JOIN billing      b ON b.customerID = c.customerID
LEFT JOIN churn_labels l ON l.customerID = c.customerID
"""

DIM_SQL = """
CREATE OR REPLACE TABLE dim_contract AS SELECT ROW_NUMBER() OVER (ORDER BY contract) AS contract_key, contract
    FROM (SELECT DISTINCT contract FROM fact_customer);
CREATE OR REPLACE TABLE dim_internet AS SELECT ROW_NUMBER() OVER (ORDER BY internet_service) AS internet_key, internet_service
    FROM (SELECT DISTINCT internet_service FROM fact_customer);
CREATE OR REPLACE TABLE dim_payment  AS SELECT ROW_NUMBER() OVER (ORDER BY payment_method) AS payment_key, payment_method
    FROM (SELECT DISTINCT payment_method FROM fact_customer);
CREATE OR REPLACE TABLE fact_customer_star AS
SELECT f.customer_id, dc.contract_key, di.internet_key, dp.payment_key, f.tenure, f.monthly_charges, f.total_charges, f.churned
FROM fact_customer f
JOIN dim_contract dc USING (contract)
JOIN dim_internet di USING (internet_service)
JOIN dim_payment  dp USING (payment_method);
"""


def build_warehouse(con: duckdb.DuckDBPyConnection) -> None:
    """OLTP -> analytical mart (ELT inside the database)."""
    con.execute(FACT_CUSTOMER_SQL)
    for stmt in [s for s in DIM_SQL.split(";") if s.strip()]:
        con.execute(stmt)


ANALYTIC_QUERIES: dict[str, str] = {
    "Churn and lost MRR by contract (star join)": """
        SELECT dc.contract, COUNT(*) AS customers, ROUND(AVG(f.churned) * 100, 1) AS churn_pct,
               ROUND(SUM(CASE WHEN f.churned = 1 THEN f.monthly_charges END), 0) AS lost_mrr
        FROM fact_customer_star f JOIN dim_contract dc USING (contract_key)
        GROUP BY dc.contract ORDER BY churn_pct DESC""",
    "Pareto of lost MRR by contract x internet (CTE + window functions)": """
        WITH seg AS (
            SELECT dc.contract, di.internet_service, COUNT(*) AS customers,
                   SUM(CASE WHEN f.churned = 1 THEN f.monthly_charges ELSE 0 END) AS lost_mrr
            FROM fact_customer_star f
            JOIN dim_contract dc USING (contract_key) JOIN dim_internet di USING (internet_key)
            GROUP BY 1, 2)
        SELECT contract, internet_service, customers, ROUND(lost_mrr, 0) AS lost_mrr,
               ROUND(100 * lost_mrr / SUM(lost_mrr) OVER (), 1)                                   AS share_pct,
               ROUND(100 * SUM(lost_mrr) OVER (ORDER BY lost_mrr DESC) / SUM(lost_mrr) OVER (), 1) AS cumulative_pct,
               RANK() OVER (ORDER BY lost_mrr DESC)                                               AS rnk
        FROM seg ORDER BY rnk""",
    "Churn by tenure band (CASE + HAVING)": """
        SELECT CASE WHEN tenure <= 6 THEN '0-6' WHEN tenure <= 12 THEN '7-12' WHEN tenure <= 24 THEN '13-24'
                    WHEN tenure <= 48 THEN '25-48' ELSE '49-72' END AS tenure_band,
               COUNT(*) AS customers, ROUND(AVG(churned) * 100, 1) AS churn_pct
        FROM fact_customer GROUP BY 1 HAVING COUNT(*) >= 100 ORDER BY MIN(tenure)""",
    "Highest-churn payment method within each contract (ROW_NUMBER, top-N per group)": """
        WITH g AS (SELECT contract, payment_method, COUNT(*) AS n, AVG(churned) AS churn FROM fact_customer GROUP BY 1, 2 HAVING COUNT(*) >= 200)
        SELECT contract, payment_method, n, ROUND(churn * 100, 1) AS churn_pct FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY contract ORDER BY churn DESC) AS rn FROM g) WHERE rn = 1 ORDER BY contract""",
    "Cross-sell audience: internet customers without TechSupport AND OnlineSecurity (churn gap)": """
        SELECT CASE WHEN tech_support = 'No' AND online_security = 'No' THEN 'neither' ELSE 'at least one' END AS protection,
               COUNT(*) AS customers, ROUND(AVG(churned) * 100, 1) AS churn_pct, ROUND(AVG(monthly_charges), 1) AS avg_monthly
        FROM fact_customer WHERE internet_service <> 'No' GROUP BY 1 ORDER BY 1""",
}


def run_query(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def export_sql_file(path: str | Path) -> Path:
    """Write every query to one commented .sql file for GitHub readers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = ["-- Customer churn project: SQL cookbook (DuckDB dialect). Generated from src/sql_demo.py.\n"]
    parts += [f"\n-- ===== JOIN: {k} =====\n{v.strip()};\n" for k, v in JOIN_QUERIES.items()]
    parts += [f"\n-- ===== PITFALL: {k} =====\n{v.strip()};\n" for k, v in PITFALL_QUERIES.items()]
    parts += [f"\n-- ===== ETL: operational tables -> analytical fact =====\n{FACT_CUSTOMER_SQL.strip()};\n",
              f"\n-- ===== Star-schema dimensions =====\n{DIM_SQL.strip()}\n"]
    parts += [f"\n-- ===== ANALYSIS: {k} =====\n{v.strip()};\n" for k, v in ANALYTIC_QUERIES.items()]
    path.write_text("".join(parts), encoding="utf-8")
    return path
