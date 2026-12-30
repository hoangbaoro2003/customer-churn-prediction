-- DuckDB; run from the project root.
-- Recreate threshold metrics from held-out test scores.
-- Threshold 0.245 was selected with training OOF predictions and recorded in models/metrics.json.
-- This query does not tune a threshold on the test set.
CREATE OR REPLACE VIEW scored_customers AS
SELECT * FROM read_csv_auto('data/processed/scored_customers.csv', header = true);

WITH test_rows AS (
    SELECT CAST(Churn AS INTEGER) AS actual,
           (churn_probability >= 0.245)::INTEGER AS predicted
    FROM scored_customers
    WHERE split = 'test'
), counts AS (
    SELECT COUNT(*) AS n,
           COUNT(*) FILTER (WHERE actual = 1 AND predicted = 1) AS tp,
           COUNT(*) FILTER (WHERE actual = 0 AND predicted = 1) AS fp,
           COUNT(*) FILTER (WHERE actual = 0 AND predicted = 0) AS tn,
           COUNT(*) FILTER (WHERE actual = 1 AND predicted = 0) AS fn
    FROM test_rows
)
SELECT n, tp, fp, tn, fn,
       ROUND(tp::DOUBLE / NULLIF(tp + fp, 0), 4) AS precision,
       ROUND(tp::DOUBLE / NULLIF(tp + fn, 0), 4) AS recall,
       ROUND(2.0 * tp / NULLIF(2 * tp + fp + fn, 0), 4) AS f1,
       ROUND((tp + tn)::DOUBLE / NULLIF(n, 0), 4) AS accuracy
FROM counts;

-- Ranking capacity: compare the top 20% of held-out customers with the full test set.
WITH ranked AS (
    SELECT CAST(Churn AS INTEGER) AS actual, churn_probability,
           NTILE(5) OVER (ORDER BY churn_probability DESC) AS risk_fifth
    FROM scored_customers
    WHERE split = 'test'
)
SELECT COUNT(*) FILTER (WHERE risk_fifth = 1) AS top_20_customers,
       ROUND(AVG(actual) FILTER (WHERE risk_fifth = 1), 4) AS top_20_churn_rate,
       ROUND(AVG(actual), 4) AS test_churn_rate,
       ROUND(AVG(actual) FILTER (WHERE risk_fifth = 1) / NULLIF(AVG(actual), 0), 4) AS lift_top_20
FROM ranked;
