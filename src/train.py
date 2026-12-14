"""Train, compare, and persist customer purchase classifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "Age", "Gender", "AnnualIncome", "NumberOfPurchases",
    "ProductCategory", "TimeSpentOnWebsite", "LoyaltyProgram", "DiscountsAvailed",
]
TARGET = "PurchaseStatus"
CATEGORICAL = ["Gender", "ProductCategory", "LoyaltyProgram"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])


def build_models(random_state: int) -> dict:
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=random_state, class_weight="balanced",
            n_jobs=-1, min_samples_leaf=2,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state, n_estimators=150),
        "KNeighbors": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "SGD": SGDClassifier(random_state=random_state, max_iter=2000, tol=1e-3,
                             class_weight="balanced"),
        "SVC": SVC(probability=True, class_weight="balanced", random_state=random_state),
    }


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download customer_purchase_data.csv "
            "and place it at data/customer_purchase_data.csv."
        )
    frame = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = frame[FEATURES + [TARGET]].copy()
    frame = frame.dropna(subset=[TARGET])
    if frame.empty:
        raise ValueError("No rows remain after removing rows with a missing target.")
    return frame


def _safe_auc(model, x_test, y_test, classes):
    if len(classes) < 2:
        return np.nan
    try:
        probabilities = model.predict_proba(x_test)
        if len(classes) == 2:
            return roc_auc_score(y_test, probabilities[:, 1])
        return roc_auc_score(y_test, probabilities, multi_class="ovr", average="weighted",
                             labels=model.named_steps["classifier"].classes_)
    except (ValueError, AttributeError):
        return np.nan


def train(data_path: str, output_dir: str, report_dir: str,
          test_size: float = 0.25, random_state: int = 42) -> dict:
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.10 and 0.40.")
    df = load_dataset(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    if y.nunique() < 2:
        raise ValueError("PurchaseStatus must contain at least two classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model_results = []
    fitted = {}
    for name, estimator in build_models(random_state).items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ])
        try:
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            row = {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision_weighted": precision_score(y_test, predictions, average="weighted", zero_division=0),
                "recall_weighted": recall_score(y_test, predictions, average="weighted", zero_division=0),
                "f1_weighted": f1_score(y_test, predictions, average="weighted", zero_division=0),
                "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
                "roc_auc": _safe_auc(pipeline, X_test, y_test, pipeline.classes_),
            }
            model_results.append(row)
            fitted[name] = (pipeline, predictions)
        except Exception as exc:
            model_results.append({"model": name, "error": str(exc)})

    valid = [r for r in model_results if "f1_weighted" in r and np.isfinite(r["f1_weighted"])]
    if not valid:
        raise RuntimeError("All candidate models failed. Check the dataset and dependencies.")
    best_row = max(valid, key=lambda r: r["f1_weighted"])
    best_name = best_row["model"]
    best_model, best_predictions = fitted[best_name]

    out_dir, rep_dir = Path(output_dir), Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_dir / "best_model.joblib")
    metadata = {
        "selected_model": best_name,
        "features": FEATURES,
        "target": TARGET,
        "test_size": test_size,
        "random_state": random_state,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "classes": [str(v) for v in best_model.classes_],
        "selection_metric": "f1_weighted",
        "note": "Holdout metrics from this run; not a guarantee of future performance.",
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(model_results).to_csv(rep_dir / "model_comparison.csv", index=False)
    report = classification_report(y_test, best_predictions, output_dict=True, zero_division=0)
    (rep_dir / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    labels = list(best_model.classes_)
    pd.DataFrame(confusion_matrix(y_test, best_predictions, labels=labels),
                 index=[f"actual_{v}" for v in labels],
                 columns=[f"predicted_{v}" for v in labels]).to_csv(rep_dir / "confusion_matrix.csv")
    summary = {**metadata, "best_holdout_metrics": best_row}
    (rep_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/customer_purchase_data.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    result = train(args.data, args.output_dir, args.report_dir, args.test_size, args.random_state)
    print(f"Selected model: {result['selected_model']}")
    print("Holdout metrics:", json.dumps(result["best_holdout_metrics"], indent=2, default=float))


if __name__ == "__main__":
    main()
