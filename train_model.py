"""Train and compare Logistic Regression and Random Forest churn models."""
from pathlib import Path
import json
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customer_churn.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def train(verbose=True):
    """Train both models, save the best one and return the metrics dictionary."""
    df = pd.read_csv(DATA)
    target = (df["churn"].str.lower() == "yes").astype(int)
    # customer_id is an identifier, not a useful predictive feature.
    X = df.drop(columns=["churn", "customer_id"])
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.20, random_state=42, stratify=target
    )
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }
    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": round(float(accuracy_score(y_test,pred)),4),
            "precision": round(float(precision_score(y_test,pred,zero_division=0)),4),
            "recall": round(float(recall_score(y_test,pred,zero_division=0)),4),
            "f1_score": round(float(f1_score(y_test,pred,zero_division=0)),4),
            "roc_auc": round(float(roc_auc_score(y_test,proba)),4)
        }
        results[name] = metrics
        fitted[name] = pipe
        if verbose:
            print(f"\n{name}\n{json.dumps(metrics, indent=2)}")
            print(classification_report(y_test,pred,zero_division=0))
            print("Confusion matrix:\n", confusion_matrix(y_test,pred))

    # Select the model with the higher ROC-AUC on the held-out test set.
    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    joblib.dump(fitted[best_name], MODEL_DIR/"churn_model.joblib")
    summary = {"selected_model":best_name,"models":results,"sklearn_version":sklearn.__version__}
    with open(MODEL_DIR/"metrics.json","w") as f:
        json.dump(summary,f,indent=2)
    with open(MODEL_DIR/"feature_columns.json","w") as f:
        json.dump(X.columns.tolist(),f,indent=2)
    if verbose:
        print(f"\nSelected model: {best_name}")
        print(f"Saved model to {MODEL_DIR/'churn_model.joblib'}")
    return summary

def main():
    train(verbose=True)

if __name__ == "__main__":
    main()
