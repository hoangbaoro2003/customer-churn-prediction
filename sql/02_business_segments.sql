-- DuckDB; run from the project root.
-- Churn rates by contract, payment, internet service, and tenure band.
CREATE OR REPLACE VIEW raw_customers AS
SELECT * FROM read_csv_auto('data/raw/Telco_Customer_Churn_Synthetic_20k.csv', header = true);

SELECT 'contract' AS dimension, Contract AS segment,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG((Churn = 'Yes')::INT), 2) AS churn_rate_pct,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM raw_customers
GROUP BY Contract
UNION ALL
SELECT 'payment_method', PaymentMethod, COUNT(*),
       ROUND(100.0 * AVG((Churn = 'Yes')::INT), 2),
       ROUND(AVG(MonthlyCharges), 2)
FROM raw_customers
GROUP BY PaymentMethod
UNION ALL
SELECT 'internet_service', InternetService, COUNT(*),
       ROUND(100.0 * AVG((Churn = 'Yes')::INT), 2),
       ROUND(AVG(MonthlyCharges), 2)
FROM raw_customers
GROUP BY InternetService
ORDER BY dimension, churn_rate_pct DESC;

-- Tenure bands make lifecycle differences easier to discuss than a raw average.
SELECT CASE WHEN tenure <= 6 THEN '0-6 months'
            WHEN tenure <= 12 THEN '7-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '49-72 months' END AS tenure_band,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG((Churn = 'Yes')::INT), 2) AS churn_rate_pct
FROM raw_customers
GROUP BY tenure_band
ORDER BY MIN(tenure);
