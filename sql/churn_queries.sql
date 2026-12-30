-- Customer churn project: SQL cookbook (DuckDB dialect). Generated from src/sql_demo.py.

-- ===== JOIN: INNER JOIN =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c INNER JOIN billing_feed b ON c.customerID = b.customerID;

-- ===== JOIN: LEFT JOIN =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID;

-- ===== JOIN: RIGHT JOIN =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c RIGHT JOIN billing_feed b ON c.customerID = b.customerID;

-- ===== JOIN: FULL OUTER JOIN =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c FULL OUTER JOIN billing_feed b ON c.customerID = b.customerID;

-- ===== JOIN: ANTI: customers without a bill (LEFT + IS NULL) =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID WHERE b.customerID IS NULL;

-- ===== JOIN: ANTI: orphan bills without a customer (RIGHT + IS NULL) =====
SELECT c.customerID AS customer_id, b.customerID AS billing_id, b.MonthlyCharges AS monthly_charges FROM customers c RIGHT JOIN billing_feed b ON c.customerID = b.customerID WHERE c.customerID IS NULL;

-- ===== JOIN: ANTI via NOT EXISTS (same as above, often faster/safer) =====
SELECT c.customerID AS customer_id, NULL AS billing_id, NULL AS monthly_charges FROM customers c WHERE NOT EXISTS (SELECT 1 FROM billing_feed b WHERE b.customerID = c.customerID);

-- ===== PITFALL: LEFT JOIN + WHERE on right table (becomes INNER) =====
SELECT COUNT(*) AS n FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID WHERE b.MonthlyCharges > 0;

-- ===== PITFALL: LEFT JOIN + same filter in ON (stays LEFT) =====
SELECT COUNT(*) AS n FROM customers c LEFT JOIN billing_feed b ON c.customerID = b.customerID AND b.MonthlyCharges > 0;

-- ===== PITFALL: Fan-out: SUM(MonthlyCharges) after joining a 1-to-many table (WRONG) =====
SELECT SUM(b.MonthlyCharges) AS mrr FROM billing b JOIN support_tickets t ON b.customerID = t.customerID;

-- ===== PITFALL: Fan-out fixed: aggregate the many-side first (RIGHT) =====
SELECT SUM(b.MonthlyCharges) AS mrr FROM billing b JOIN (SELECT DISTINCT customerID FROM support_tickets) t ON b.customerID = t.customerID;

-- ===== PITFALL: COUNT(*) vs COUNT(TotalCharges) vs COUNT(DISTINCT customerID) =====
SELECT COUNT(*) AS count_star, COUNT(TotalCharges) AS count_col, COUNT(DISTINCT customerID) AS count_distinct_id FROM billing;

-- ===== ETL: operational tables -> analytical fact =====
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
LEFT JOIN churn_labels l ON l.customerID = c.customerID;

-- ===== Star-schema dimensions =====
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

-- ===== ANALYSIS: Churn and lost MRR by contract (star join) =====
SELECT dc.contract, COUNT(*) AS customers, ROUND(AVG(f.churned) * 100, 1) AS churn_pct,
               ROUND(SUM(CASE WHEN f.churned = 1 THEN f.monthly_charges END), 0) AS lost_mrr
        FROM fact_customer_star f JOIN dim_contract dc USING (contract_key)
        GROUP BY dc.contract ORDER BY churn_pct DESC;

-- ===== ANALYSIS: Pareto of lost MRR by contract x internet (CTE + window functions) =====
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
        FROM seg ORDER BY rnk;

-- ===== ANALYSIS: Churn by tenure band (CASE + HAVING) =====
SELECT CASE WHEN tenure <= 6 THEN '0-6' WHEN tenure <= 12 THEN '7-12' WHEN tenure <= 24 THEN '13-24'
                    WHEN tenure <= 48 THEN '25-48' ELSE '49-72' END AS tenure_band,
               COUNT(*) AS customers, ROUND(AVG(churned) * 100, 1) AS churn_pct
        FROM fact_customer GROUP BY 1 HAVING COUNT(*) >= 100 ORDER BY MIN(tenure);

-- ===== ANALYSIS: Highest-churn payment method within each contract (ROW_NUMBER, top-N per group) =====
WITH g AS (SELECT contract, payment_method, COUNT(*) AS n, AVG(churned) AS churn FROM fact_customer GROUP BY 1, 2 HAVING COUNT(*) >= 200)
        SELECT contract, payment_method, n, ROUND(churn * 100, 1) AS churn_pct FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY contract ORDER BY churn DESC) AS rn FROM g) WHERE rn = 1 ORDER BY contract;

-- ===== ANALYSIS: Cross-sell audience: internet customers without TechSupport AND OnlineSecurity (churn gap) =====
SELECT CASE WHEN tech_support = 'No' AND online_security = 'No' THEN 'neither' ELSE 'at least one' END AS protection,
               COUNT(*) AS customers, ROUND(AVG(churned) * 100, 1) AS churn_pct, ROUND(AVG(monthly_charges), 1) AS avg_monthly
        FROM fact_customer WHERE internet_service <> 'No' GROUP BY 1 ORDER BY 1;
