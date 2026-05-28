from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = Path("lifestyle_dataset/alzheimers_disease_data.csv")
MODEL_PATH = Path("alzheimers_xgb_pipeline.pkl")
SUMMARY_PATH = Path("lifestyle_dataset/lifestyle_training_summary.json")

TARGET = "Diagnosis"
DROP_COLUMNS = ["PatientID", "DoctorInCharge"]


XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}


def build_model() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(**XGB_PARAMS)),
    ])


def evaluate_cv(X: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = build_model()
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={"acc": "accuracy", "f1": "f1_macro"},
        n_jobs=1,
    )
    return {
        "acc_mean": float(np.mean(scores["test_acc"])),
        "acc_std": float(np.std(scores["test_acc"])),
        "f1_mean": float(np.mean(scores["test_f1"])),
        "f1_std": float(np.std(scores["test_f1"])),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing lifestyle dataset: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found")

    y = pd.to_numeric(df[TARGET], errors="coerce").astype(int)
    feature_columns = [c for c in df.columns if c != TARGET and c not in DROP_COLUMNS]
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")

    cv_scores = evaluate_cv(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    holdout_acc = float(accuracy_score(y_test, preds))
    holdout_f1 = float(f1_score(y_test, preds, average="macro"))

    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "target": TARGET,
        "drop_columns": DROP_COLUMNS,
        "algorithm": "xgboost",
        "xgb_params": XGB_PARAMS,
        "cv": cv_scores,
        "holdout": {
            "acc": holdout_acc,
            "f1_macro": holdout_f1,
        },
    }
    joblib.dump(bundle, MODEL_PATH)

    summary = {
        "data_path": str(DATA_PATH),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target": TARGET,
        "class_distribution": y.value_counts().to_dict(),
        "algorithm": "xgboost",
        "xgb_params": XGB_PARAMS,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "cv": cv_scores,
        "holdout": {
            "acc": holdout_acc,
            "f1_macro": holdout_f1,
        },
        "model_path": str(MODEL_PATH),
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Lifestyle training complete")
    print("algorithm: xgboost")
    print(
        "cv acc/f1:",
        f"{cv_scores['acc_mean']:.4f} +/- {cv_scores['acc_std']:.4f}",
        f"{cv_scores['f1_mean']:.4f} +/- {cv_scores['f1_std']:.4f}",
    )
    print("holdout acc/f1:", f"{holdout_acc:.4f}", f"{holdout_f1:.4f}")
    print("saved:", MODEL_PATH)
    print("summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
