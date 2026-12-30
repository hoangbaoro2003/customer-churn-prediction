-- DuckDB; descriptive segments for discussion, not causal treatment effects.
CREATE OR REPLACE VIEW scored_customers AS
SELECT * FROM read_csv_auto('data/processed/scored_customers.csv', header = true);

SELECT Contract,
       CASE WHEN tenure <= 12 THEN 'First year' ELSE 'Over one year' END AS lifecycle,
       churn_risk_tier,
       COUNT(*) AS customers,
       ROUND(AVG(churn_probability), 3) AS avg_predicted_risk,
       ROUND(AVG(CAST(Churn AS INTEGER)), 3) AS observed_churn_rate,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM scored_customers
GROUP BY Contract, lifecycle, churn_risk_tier
HAVING COUNT(*) >= 30
ORDER BY avg_predicted_risk DESC, customers DESC;
