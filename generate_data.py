"""Regenerate the included synthetic teaching dataset.

Examples
--------
python generate_data.py                       # recreates data/customer_churn.csv
python generate_data.py --rows 100 --seed 7 --no-label --out data/sample_upload.csv
    # makes a small, brand-new file without the churn column to test the upload feature
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def generate(n=2500, seed=42, include_label=True):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly = np.clip(rng.normal(70, 25, n), 18, 130).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.56,.24,.20])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[.48,.42,.10])
    support = rng.choice(["Yes","No"], n, p=[.32,.68])
    payment = rng.choice(["Electronic check","Mailed check","Bank transfer","Credit card"], n)
    paperless = rng.choice(["Yes","No"], n, p=[.65,.35])
    senior = rng.choice(["Yes","No"], n, p=[.17,.83])
    partner = rng.choice(["Yes","No"], n)
    dependents = rng.choice(["Yes","No"], n, p=[.28,.72])
    tech = rng.choice(["Yes","No","No internet"], n, p=[.30,.60,.10])
    security = rng.choice(["Yes","No","No internet"], n, p=[.28,.62,.10])
    z = (1 + 1.0*(contract=="Month-to-month") - .85*(contract=="Two year")
         - .045*tenure + .018*(monthly-70) + .55*(support=="No")
         + .35*(tech=="No") + .25*(payment=="Electronic check")
         + .25*(senior=="Yes") - .35*(partner=="Yes") - .30*(dependents=="Yes"))
    p = 1/(1+np.exp(-z))
    churn = rng.binomial(1,p)
    data = pd.DataFrame({
        "customer_id":[f"CUST{i:05d}" for i in range(1,n+1)],
        "gender":rng.choice(["Female","Male"],n), "senior_citizen":senior,
        "partner":partner, "dependents":dependents, "tenure_months":tenure,
        "phone_service":rng.choice(["Yes","No"],n,p=[.9,.1]),
        "internet_service":internet, "online_security":security,
        "tech_support":tech, "contract":contract, "paperless_billing":paperless,
        "payment_method":payment, "monthly_charges":monthly,
        "total_charges":(tenure*monthly+rng.normal(0,45,n)).clip(0).round(2),
        "customer_support_calls":np.clip(rng.poisson(1.4+.7*(churn==1),n),0,10),
        "churn":np.where(churn==1,"Yes","No")
    })
    data.loc[rng.choice(n,max(1, round(n*0.0072)),replace=False),"online_security"] = np.nan
    if not include_label:
        data = data.drop(columns=["churn"])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=2500, help="number of customers (default 2500)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--no-label", action="store_true", help="leave out the churn column")
    parser.add_argument("--out", default=str(ROOT/"data"/"customer_churn.csv"), help="output CSV path")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generate(args.rows, args.seed, include_label=not args.no_label)
    data.to_csv(out, index=False)
    print(f"Created {len(data)} rows at {out}")
