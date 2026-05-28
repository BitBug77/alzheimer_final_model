from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TRAIN_PATH = Path("voice_features_dataset/Xunfei/xunfei_train_asr.csv")
TEST_PATH = Path("voice_features_dataset/Xunfei/xunfei_test_asr.csv")
TARGET = "ad"
DROP_COLS = {"ad", "id", "CTP_MFCC", "CTP_TF-IDF"}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
}


def build_pipeline(feature_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            feature_columns,
        )
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(**XGB_PARAMS)),
    ])


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    features = [c for c in train_df.columns if c not in DROP_COLS]

    X_train = train_df[features].apply(pd.to_numeric, errors="coerce")
    y_train = train_df[TARGET].astype(int)
    X_test = test_df[features].apply(pd.to_numeric, errors="coerce")
    y_test = test_df[TARGET].astype(int)

    # Step 1: Fit XGBoost ranker on training data only.
    ranker = XGBClassifier(**XGB_PARAMS)
    ranker.fit(X_train.fillna(X_train.median(numeric_only=True)), y_train)

    # Step 2: Sort columns by XGBoost feature importance.
    importances = ranker.feature_importances_
    ranked = [f for f, _ in sorted(zip(features, importances), key=lambda kv: kv[1], reverse=True)]

    # Step 3: Evaluate TOP-K subsets on held-out test split.
    for k in [10, 12, 15, 18, 20, 25, 30, len(ranked)]:
        cols = ranked[:k]
        model = build_pipeline(cols)
        model.fit(train_df[cols].apply(pd.to_numeric, errors="coerce"), y_train)
        pred = model.predict(test_df[cols].apply(pd.to_numeric, errors="coerce"))
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        print(f"TOP_{k:>2} acc={acc:.4f} f1={f1:.4f}")

    print("\nTop 15 XGBoost-ranked features:")
    for i, feat in enumerate(ranked[:15], start=1):
        print(f"{i:2d}. {feat}")


if __name__ == "__main__":
    main()
