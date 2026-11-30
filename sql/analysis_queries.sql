-- 1. Total customers
SELECT COUNT(*) AS total_customers FROM customers;

-- 2. Churn count and churn rate
SELECT
  churn,
  COUNT(*) AS customers,
  ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 2) AS pct
FROM customers
GROUP BY churn;

-- 3. Churn rate by contract
SELECT contract,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_pct
FROM customers
GROUP BY contract
ORDER BY churn_pct DESC;

-- 4. Average monthly charge by churn status
SELECT churn, ROUND(AVG(monthly_charges),2) AS avg_monthly_charge
FROM customers
GROUP BY churn;

-- 5. Churn rate by payment method
SELECT payment_method,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_pct
FROM customers
GROUP BY payment_method
ORDER BY churn_pct DESC;

-- 6. Customers with short tenure and month-to-month contracts
SELECT customer_id, tenure_months, contract, monthly_charges, churn
FROM customers
WHERE tenure_months <= 12 AND contract='Month-to-month'
ORDER BY monthly_charges DESC
LIMIT 30;
