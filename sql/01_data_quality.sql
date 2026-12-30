-- DuckDB; run from the project root.
-- Baseline quality checks against the raw project dataset.
CREATE OR REPLACE VIEW raw_customers AS
SELECT * FROM read_csv_auto('data/raw/Telco_Customer_Churn_Synthetic_20k.csv', header = true);

-- Row count, unique IDs, duplicate IDs, missing core fields.
SELECT
    COUNT(*) AS row_count,
    COUNT(DISTINCT customerID) AS unique_customers,
    COUNT(*) - COUNT(DISTINCT customerID) AS duplicate_id_rows,
    COUNT(*) FILTER (WHERE customerID IS NULL OR customerID = '') AS missing_customer_id,
    COUNT(*) FILTER (WHERE MonthlyCharges IS NULL) AS missing_monthly_charges,
    COUNT(*) FILTER (WHERE TotalCharges IS NULL) AS missing_total_charges
FROM raw_customers;

-- Target distribution and observed churn rate.
SELECT Churn, COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM raw_customers
GROUP BY Churn
ORDER BY Churn;
