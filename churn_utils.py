"""Helpers that turn an uploaded customer CSV into churn predictions.

The Streamlit app (app.py) stays small because all of the data checking and
prediction logic lives here, where it can also be reused or tested on its own.
"""
from dataclasses import dataclass, field
from pathlib import Path
import difflib
import io
import json
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_churn.csv"
SAMPLE_UPLOAD_PATH = ROOT / "data" / "sample_upload.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

# Probability bands used to label customers as Low / Medium / High risk.
MEDIUM_RISK = 0.35
HIGH_RISK = 0.65

ID_COLUMN_NAMES = ("customer_id", "customerid", "id")
LABEL_COLUMN_NAME = "churn"
RESULT_COLUMNS = ("churn_probability", "predicted_churn", "risk_level")


class InputError(ValueError):
    """The uploaded file cannot be used. The message is safe to show to the user."""


@dataclass
class ScoredUpload:
    """Everything the app needs after an uploaded file has been scored."""
    data: pd.DataFrame                 # the uploaded rows, original column names kept
    probabilities: np.ndarray          # churn probability for each row
    warnings: list = field(default_factory=list)
    id_column: str = None              # name of the customer-id column, if there is one
    label_column: str = None           # name of a real "churn" column, if there is one
    conversions: pd.DataFrame = None   # values that were automatically matched to training categories


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def model_is_current():
    """True if a saved model exists and was trained with this scikit-learn version."""
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        return False
    try:
        saved = json.loads(METRICS_PATH.read_text()).get("sklearn_version")
    except (OSError, ValueError):
        return False
    return saved == sklearn.__version__


def load_or_train_model():
    """Load the saved model. If it is missing or outdated, train a new one first."""
    if model_is_current():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass  # unreadable file -> fall through and retrain
    from train_model import train
    train(verbose=False)
    return joblib.load(MODEL_PATH)


def get_schema(model):
    """Read which columns the trained model expects, and the category values it knows."""
    prep = model.named_steps["preprocessor"]
    columns = {name: list(cols) for name, _, cols in prep.transformers_}
    numeric, categorical = columns["numeric"], columns["categorical"]
    encoder = prep.named_transformers_["categorical"].named_steps["onehot"]
    allowed = {col: [str(v) for v in cats] for col, cats in zip(categorical, encoder.categories_)}
    required = list(getattr(model, "feature_names_in_", numeric + categorical))
    return {"numeric": numeric, "categorical": categorical, "allowed": allowed, "required": required}


def describe_schema(schema):
    """A small table that tells the user what their CSV needs to contain."""
    rows = []
    for col in schema["required"]:
        if col in schema["numeric"]:
            rows.append({"Column": col, "Type": "number", "Accepted values": "any number"})
        else:
            rows.append({"Column": col, "Type": "text", "Accepted values": " | ".join(schema["allowed"][col])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reading and cleaning the uploaded file
# ---------------------------------------------------------------------------
def normalize_name(name):
    """'Tenure Months', 'tenure-months ' and 'TENURE_MONTHS' all become 'tenure_months'."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def read_csv_bytes(data):
    """Turn uploaded bytes into a DataFrame, with friendly errors for bad files."""
    if not data or not data.strip():
        raise InputError("The uploaded file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")  # common for CSVs saved by older Excel versions
    try:
        df = pd.read_csv(io.StringIO(text))
        if df.shape[1] == 1:  # maybe a ';', tab or '|' separated file (common in Excel exports)
            header = text.splitlines()[0]
            for sep in (";", "\t", "|"):
                if sep in header:
                    df = pd.read_csv(io.StringIO(text), sep=sep)
                    break
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise InputError(f"This file could not be read as a CSV ({str(exc).strip()}).") from exc
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise InputError("The file has column names but no customer rows.")
    return df


# ---------------------------------------------------------------------------
# Matching uploaded values to the categories seen in the training data
# ---------------------------------------------------------------------------
TRUE_CODES = {"1", "1.0", "true", "t", "y", "yes"}
FALSE_CODES = {"0", "0.0", "false", "f", "n", "no"}


def _key(text):
    """A comparable form of a value: lower case, no (brackets), no punctuation.

    'Bank transfer (automatic)' -> 'bank transfer', 'Month-to-month' -> 'month to month'.
    """
    text = re.sub(r"\([^)]*\)", " ", str(text).lower())
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text).split())


def build_value_matcher(allowed):
    """Create a function that converts an uploaded value into one of the training categories.

    `allowed` is the list of categories the model saw during training for this column, so nothing
    here is specific to one dataset. The rules are tried in order and the first match wins:
      1. same text ignoring case, spaces, punctuation and (brackets)   'Credit card (automatic)' -> 'Credit card'
      2. 0/1 or true/false for a column that is Yes/No in the training data   1 -> 'Yes'
      3. a training category at the start of the value                 'No internet service' -> 'No internet'
      4. a short form that fits exactly one category                   'M' -> 'Male'
      5. a very close spelling                                         'Fibre optic' -> 'Fiber optic'
    Returns None when nothing matches safely. The value is then left alone and flagged as unknown.
    """
    by_key = {_key(v): v for v in allowed}
    has_yes_no = "yes" in by_key and "no" in by_key

    def match(value):
        raw = str(value).strip().lower()
        key = _key(value)
        if not key and not raw:
            return None
        if key in by_key:                                                    # rule 1
            return by_key[key]
        if has_yes_no:                                                       # rule 2
            if raw in TRUE_CODES:
                return by_key["yes"]
            if raw in FALSE_CODES:
                return by_key["no"]
        words = key.split()
        starts = [(len(k.split()), cat) for k, cat in by_key.items()
                  if k and words[:len(k.split())] == k.split()]
        if starts:                                                           # rule 3: longest wins
            return max(starts)[1]
        short = [cat for k, cat in by_key.items() if key and k.startswith(key)]
        if len(short) == 1:                                                  # rule 4
            return short[0]
        close = difflib.get_close_matches(key, list(by_key), n=2, cutoff=0.85)
        if close:                                                            # rule 5
            best = difflib.SequenceMatcher(None, key, close[0]).ratio()
            second = difflib.SequenceMatcher(None, key, close[1]).ratio() if len(close) > 1 else 0
            if best - second > 0.05:
                return by_key[close[0]]
        return None

    return match


def prepare_features(raw, schema):
    """Clean the uploaded table so it matches what the model was trained on.

    Returns (features, warnings, conversions). Raises InputError if required columns are missing.
    `conversions` lists every value that was automatically matched to a training category.
    """
    warnings = []
    conversions = []
    df = raw.copy()
    df.columns = [normalize_name(c) for c in df.columns]

    # Accept common column names from the earlier version of this project and
    # common telecom CSV exports (e.g. SeniorCitizen, tenure, PhoneService).
    aliases = {
        "customerid": "customer_id",
        "seniorcitizen": "senior_citizen",
        "tenure": "tenure_months",
        "phoneservice": "phone_service",
        "internetservice": "internet_service",
        "onlinesecurity": "online_security",
        "techsupport": "tech_support",
        "paperlessbilling": "paperless_billing",
        "paymentmethod": "payment_method",
        "monthlycharges": "monthly_charges",
        "totalcharges": "total_charges",
        "customersupportcalls": "customer_support_calls",
    }
    df = df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})
    df = df.loc[:, ~df.columns.duplicated()]  # keep the first of any duplicated names

    # Older CSVs did not contain support-call counts. Fill that one feature
    # with the median from the project's training data and tell the user.
    compatibility_warnings = []
    if "customer_support_calls" in schema["required"] and "customer_support_calls" not in df.columns:
        training = pd.read_csv(DATA_PATH)
        default_calls = float(pd.to_numeric(training["customer_support_calls"], errors="coerce").median())
        df["customer_support_calls"] = default_calls
        compatibility_warnings.append(
            "`customer_support_calls` was not present in your CSV (older file format). "
            f"Used the training-data median ({default_calls:g}) for every row."
        )

    missing = [c for c in schema["required"] if c not in df.columns]
    if missing:
        raise InputError(
            "Your file is missing required column(s): " + ", ".join(f"`{c}`" for c in missing)
            + ". Column names are not case-sensitive. See the 'Required columns' table for the full list."
        )

    warnings.extend(compatibility_warnings)
    X = df[schema["required"]].copy()

    for col in schema["numeric"]:
        converted = pd.to_numeric(X[col], errors="coerce")
        n_bad = int(converted.isna().sum())
        if n_bad == len(X):
            raise InputError(f"Column `{col}` contains no valid numbers.")
        if n_bad:
            warnings.append(f"`{col}`: {n_bad} blank or non-numeric value(s) were replaced with the training median.")
        if (converted < 0).any():
            warnings.append(f"`{col}`: contains negative values, which look unusual. Please double-check them.")
        X[col] = converted.astype(float)

    for col in schema["categorical"]:
        allowed = schema["allowed"][col]
        match = build_value_matcher(allowed)

        as_text = X[col].astype("object").map(lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else str(v).strip())
        if as_text.isna().all():
            raise InputError(f"Column `{col}` is empty.")

        # Work out the conversion once per distinct value, not once per row.
        counts = as_text.value_counts()
        mapping = {}
        for uploaded_value, n_rows in counts.items():
            converted = match(uploaded_value)
            if converted is None:
                continue
            mapping[uploaded_value] = converted
            if uploaded_value.lower() != converted.lower():  # ignore pure capital-letter fixes
                conversions.append({"Column": col, "Your value": uploaded_value,
                                    "Converted to": converted, "Rows": int(n_rows)})
        cleaned = as_text.map(lambda v: v if pd.isna(v) else mapping.get(v, v))

        n_blank = int(cleaned.isna().sum())
        if n_blank:
            warnings.append(f"`{col}`: {n_blank} blank value(s) were replaced with the most common training value.")
        unknown = cleaned[cleaned.notna() & ~cleaned.isin(allowed)]
        if len(unknown):
            examples = ", ".join(f"'{v}'" for v in unknown.unique()[:3])
            warnings.append(
                f"`{col}`: {len(unknown)} value(s) could not be matched to anything seen during training ({examples}). "
                f"Expected: {' | '.join(allowed)}. These rows are scored as if the value were unknown."
            )
        X[col] = cleaned

    conversion_table = pd.DataFrame(conversions, columns=["Column", "Your value", "Converted to", "Rows"])
    conversion_table = conversion_table.sort_values(["Column", "Rows"], ascending=[True, False]).reset_index(drop=True)
    return X, warnings, conversion_table


def _find_column(columns, candidates):
    for col in columns:
        if normalize_name(col) in candidates:
            return col
    return None


def score_upload(file_bytes, model):
    """Read an uploaded CSV, validate it and predict churn probabilities."""
    raw = read_csv_bytes(file_bytes)
    schema = get_schema(model)
    features, warnings, conversions = prepare_features(raw, schema)
    probabilities = model.predict_proba(features)[:, 1]
    return ScoredUpload(
        data=raw,
        probabilities=probabilities,
        warnings=warnings,
        id_column=_find_column(raw.columns, ID_COLUMN_NAMES),
        label_column=_find_column(raw.columns, (LABEL_COLUMN_NAME,)),
        conversions=conversions,
    )


# ---------------------------------------------------------------------------
# Turning probabilities into decisions
# ---------------------------------------------------------------------------
def risk_level(probabilities):
    return np.select(
        [probabilities >= HIGH_RISK, probabilities >= MEDIUM_RISK], ["High", "Medium"], default="Low"
    )


def build_results(scored, threshold=0.5):
    """Uploaded data plus the three prediction columns, placed first, sorted by risk."""
    probs = scored.probabilities
    extra = pd.DataFrame({
        "churn_probability": np.round(probs, 4),
        "predicted_churn": np.where(probs >= threshold, "Yes", "No"),
        "risk_level": risk_level(probs),
    }, index=scored.data.index)
    original = scored.data.drop(columns=[c for c in RESULT_COLUMNS if c in scored.data.columns])
    if scored.id_column:
        front = pd.concat([original[[scored.id_column]], extra], axis=1)
        rest = original.drop(columns=[scored.id_column])
    else:
        front = pd.concat([pd.Series(np.arange(1, len(original) + 1), name="row", index=original.index), extra], axis=1)
        rest = original
    return pd.concat([front, rest], axis=1).sort_values("churn_probability", ascending=False).reset_index(drop=True)


def parse_labels(series):
    """Convert a real 'churn' column (Yes/No, 1/0, True/False) to 1/0. None if unusable."""
    mapping = {"yes": 1, "y": 1, "true": 1, "1": 1, "churned": 1, "no": 0, "n": 0, "false": 0, "0": 0, "stayed": 0}
    labels = series.astype(str).str.strip().str.lower().map(mapping)
    if labels.isna().any() or labels.nunique() < 1:
        return None
    return labels.astype(int)


def evaluate(scored, threshold=0.5):
    """If the upload already contains real churn outcomes, measure how well the model did."""
    if not scored.label_column:
        return None
    y_true = parse_labels(scored.data[scored.label_column])
    if y_true is None:
        return None
    y_pred = (scored.probabilities >= threshold).astype(int)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scored.probabilities) if y_true.nunique() == 2 else None,
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }
    return result
