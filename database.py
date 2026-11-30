"""Load the CSV into SQLite and run starter SQL queries."""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "customer_churn.csv"
DB_PATH = ROOT / "data" / "customer_churn.db"

def load_database():
    df = pd.read_csv(CSV_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
    print(f"Loaded {len(df)} rows into {DB_PATH}")

if __name__ == "__main__":
    load_database()
