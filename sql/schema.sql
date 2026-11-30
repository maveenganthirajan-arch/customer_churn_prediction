-- SQLite table is created automatically by database.py using pandas.
-- This schema is provided to explain the intended fields.
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    gender TEXT,
    senior_citizen TEXT,
    partner TEXT,
    dependents TEXT,
    tenure_months INTEGER,
    phone_service TEXT,
    internet_service TEXT,
    online_security TEXT,
    tech_support TEXT,
    contract TEXT,
    paperless_billing TEXT,
    payment_method TEXT,
    monthly_charges REAL,
    total_charges REAL,
    customer_support_calls INTEGER,
    churn TEXT
);
