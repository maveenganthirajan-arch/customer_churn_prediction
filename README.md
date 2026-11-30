website:https://customerchurnprediction-74wu6y5mwmaxpdxqdnwijw.streamlit.app/
# Customer Churn Prediction System

An end-to-end beginner-to-intermediate Data Science portfolio project. It explores customer churn, stores data in SQLite, trains Logistic Regression and Random Forest models, compares their metrics, and serves predictions through a Streamlit dashboard where you can **upload a CSV of customers and download their churn predictions**.

> **Dataset note:** The included 2,500-row dataset is synthetic and created for learning. It is not real telecom customer data. Do not describe its results as real-world business performance.

## Project features
- Data exploration and cleaning with Pandas
- SQLite database and example SQL analysis
- Reproducible train/test split
- Preprocessing pipeline for numeric and categorical data
- Logistic Regression and Random Forest comparison
- Accuracy, precision, recall, F1-score and ROC-AUC
- **Upload a CSV and predict churn for every customer** (risk levels, charts, downloadable results)
- Automatic cleaning and validation of uploaded files (column names, letter case, blanks, unseen values)
- Adjustable decision threshold and optional accuracy report when the file has real `churn` labels
- Interactive Streamlit dashboard and single-customer prediction
- Reproducible synthetic data generator

## Folder structure
```text
customer_churn_prediction/
├── app.py                   # Streamlit dashboard (upload, single customer, insights)
├── churn_utils.py           # CSV validation, cleaning and prediction logic
├── train_model.py
├── database.py
├── generate_data.py
├── requirements.txt
├── README.md
├── data/
│   ├── customer_churn.csv   # training data
│   └── sample_upload.csv    # 100 new customers (no churn column) to test the upload
├── models/                  # generated after training
├── reports/                 # save your screenshots/report here
└── sql/
    ├── schema.sql
    └── analysis_queries.sql
```

## Requirements
- Python 3.10 or newer
- VS Code (recommended)
- Internet connection for installing packages

## Windows setup (PowerShell)
Open PowerShell in this project folder.

### 1. Create and activate a virtual environment
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run this for the current terminal only:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install libraries
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Check the dataset
The CSV is already included at `data/customer_churn.csv`.
To regenerate it:
```powershell
python generate_data.py
```
To create a new unlabeled file for testing uploads: `python generate_data.py --rows 200 --seed 11 --no-label --out data/my_test.csv`

### 4. Load data into SQLite
```powershell
python database.py
```
This creates `data/customer_churn.db`. Use a SQLite viewer or Python to inspect the `customers` table.

### 5. Train the models (optional)
The dashboard trains the model automatically the first time you launch it, so you can skip this step. Run it yourself to see the full evaluation printout:
```powershell
python train_model.py
```
This trains both models, prints evaluation metrics and saves:
- `models/churn_model.joblib`
- `models/metrics.json`
- `models/feature_columns.json`

The model with the higher test-set ROC-AUC is selected automatically. The test set is used for comparison in this starter project; for a more rigorous production workflow, add cross-validation and a separate validation set before final model selection.

### 6. Run the dashboard
```powershell
streamlit run app.py
```
Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

## How to predict churn from a CSV file
1. Open the **📤 Upload CSV & predict** tab.
2. Click **Browse files** and choose your CSV. To try it first, open *What should my CSV look like?* and download the sample file (or use `data/sample_upload.csv`).
3. The app scores every row and shows the number of predicted churners, high-risk customers, charts, and a table sorted from highest to lowest risk.
4. Move the **decision threshold** slider to be stricter or more sensitive.
5. Click **Download all predictions** (or high-risk customers only) to save the results as a CSV.

**Your CSV needs these columns** (names are not case-sensitive, extra columns are ignored; common public names such as `SeniorCitizen`, `tenure` and `MonthlyCharges` are recognised):

| Column | Accepted values |
|---|---|
| `gender` | Female, Male |
| `senior_citizen`, `partner`, `dependents`, `paperless_billing`, `phone_service` | Yes, No |
| `tenure_months`, `monthly_charges`, `total_charges`, `customer_support_calls` | numbers |
| `internet_service` | Fiber optic, DSL, No |
| `online_security`, `tech_support` | Yes, No, No internet |
| `contract` | Month-to-month, One year, Two year |
| `payment_method` | Electronic check, Mailed check, Bank transfer, Credit card |

`customer_id` is optional (recommended, so you can identify customers in the results). If your file also contains a real `churn` column (Yes/No), the app adds an accuracy report. Only trust that report for customers that were **not** in the training data.

**Output columns added to your data:** `churn_probability` (0-1), `predicted_churn` (Yes/No at your chosen threshold) and `risk_level` (High at 65%+, Medium at 35-65%, Low below 35%).

**`customer_support_calls` is optional.** If your file does not have it, the training median is used for every row and the app shows a warning.

### Automatic value matching (based on the training data)
Real files rarely use exactly the same wording as the training data. Before predicting, every categorical value is matched to the categories the model learned from the training data for that column. Nothing is hard-coded for one dataset. The rules are tried in this order:

| Rule | Example |
|---|---|
| Same text ignoring capital letters, spaces, punctuation and (brackets) | `Credit card (automatic)` becomes `Credit card` |
| `0/1`, `true/false`, `y/n` when the training column is Yes/No | `0` becomes `No`, `1` becomes `Yes` |
| A training category at the start of the value (longest wins) | `No internet service` becomes `No internet` |
| A short form that fits exactly one category | `M` becomes `Male` |
| A very close spelling (at least 85% similar, and clearly closer than any other category) | `Mailed chek` becomes `Mailed check` |

If nothing matches safely, the value is left as it is and flagged as unknown, because a wrong silent guess is worse than a visible warning (for example `One year` and `Two year` are never merged). The app lists every conversion it made in the panel **Values automatically converted to match the training data**. Your original file and the downloaded results keep your original values.

**Other messy data:** blank or non-numeric numbers are filled with the training median and blank categories with the most common training value, each with a warning. Missing required columns, empty files and unreadable files produce a clear error message instead of a crash.

**Public datasets work too.** A copy of the popular IBM *Telco Customer Churn* file is included at `data/Telco-Customer-Churn.csv` (source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv). Upload it and the app converts 13,161 values automatically (`SeniorCitizen` 0/1, `No internet service`, `Bank transfer (automatic)`, `Credit card (automatic)`).

### Measured result on the public Telco file (7,043 customers, never seen in training)
The model was trained only on the synthetic data, then scored this file. At the default 0.50 threshold:

| Measure | Value |
|---|---|
| ROC-AUC | 0.821 |
| Accuracy / Precision / Recall / F1 | 64.4% / 42.0% / 89.7% / 57.2% |
| Actual churn rate in the High / Medium / Low risk groups | 46.7% / 16.8% / 4.5% |
| Actual churn rate in the riskiest 10% of customers | 71.7% (overall rate is 26.5%) |

The *ranking* works, but the absolute probabilities are too high: the synthetic training data has a 55% churn rate and the Telco file has 26.5%. Raising the threshold (for example to 0.70) reduces false alarms. For realistic probabilities, retrain on real labelled data.

> The model is trained on the synthetic dataset, so it expects the column names and categories above. To predict for a different real-world dataset, rename its columns to match, or replace `data/customer_churn.csv` with your own labelled data (same columns plus `churn`) and run `python train_model.py`.

## What to study and explain
1. **Business understanding:** What does churn mean and why does it matter?
2. **Data understanding:** Explain each column and identify the target (`churn`).
3. **Data cleaning:** Explain missing values and categorical encoding.
4. **EDA:** Compare churn by contract, tenure, payment method and charges.
5. **Modeling:** Explain Logistic Regression and Random Forest.
6. **Evaluation:** Explain precision, recall, F1-score and ROC-AUC. For churn, recall can matter because missed churners may represent lost revenue.
7. **Dashboard:** Demonstrate a prediction and explain why probability is not certainty.
8. **Business action:** Propose retention calls, support improvements or contract offers for high-risk customers.

## Important machine-learning concepts
- **Target:** `churn` (Yes/No)
- **Classification:** Predicting one of two categories.
- **Preprocessing:** Median imputation and scaling for numeric columns; most-frequent imputation and one-hot encoding for categorical columns.
- **Train/test split:** 80% training and 20% testing, stratified by target.
- **Threshold:** The dashboard initially uses 0.50. The best business threshold depends on retention cost and the cost of missing churners.
- **Data leakage:** Never include the target or an identifier that reveals the answer as a model feature.

## SQL practice
Open `sql/analysis_queries.sql` and run each query against `data/customer_churn.db`.

## GitHub upload
Before pushing:
1. Keep the CSV and source files.
2. Do not upload `.venv/`, `__pycache__/` or generated database/model files unless you intentionally want to version them.
3. Add screenshots to `reports/`.
4. Add your own measured model metrics to this README only after running the training script.
5. Never claim a metric you have not measured.

## Resume bullet (edit after completing the project)
**Customer Churn Prediction System | Python, SQL, Pandas, Scikit-learn, Streamlit**
- Developed an end-to-end classification project to estimate customer churn risk using customer tenure, contract, service and billing features.
- Built and compared Logistic Regression and Random Forest pipelines with preprocessing and model evaluation.
- Created a Streamlit dashboard to explore churn patterns and generate individual customer risk estimates.
- Added a batch-prediction feature that validates and cleans uploaded customer CSVs, scores every customer, and exports risk-ranked results.

## Next improvements
- Use a recognized public telecom churn dataset and document its source.
- Add cross-validation and tune the probability threshold.
- Add feature importance / model explainability (for example, which factors push each customer's risk up).
- Let users map their own column names to the expected ones instead of renaming columns by hand.
- Deploy the app and document its limitations.
