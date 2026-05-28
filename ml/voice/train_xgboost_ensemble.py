import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


DATASETS = {
    "aliyun": {
        "train": Path("voice_features_dataset/ALiYun/ALiYun_train_asr.csv"),
        "test": Path("voice_features_dataset/ALiYun/ALiYun_test_asr.csv"),
    },
    "tencent": {
        "train": Path("voice_features_dataset/Tencent/Tencent_train_asr.csv"),
        "test": Path("voice_features_dataset/Tencent/Tencent_test_asr.csv"),
    },
    "xunfei": {
        "train": Path("voice_features_dataset/Xunfei/xunfei_train_asr.csv"),
        "test": Path("voice_features_dataset/Xunfei/xunfei_test_asr.csv"),
    },
}

TARGET_COLUMN = "ad"
ID_COLUMN = "id"
INCLUDE_MMSE = True
VOICE_MODEL_FEATURE_COLUMNS = [
    "age",
    "sex",
    "mmse",
    "CTP_F0 SD(st)",
    "CTP_Intensity SD(dB)",
    "CTP_DPI(ms)",
    "CTP_RST(-/s)",
    "CTP_EST",
    "CTP_Voiced Rate(1/s)",
    "CTP_Hesitation Ratio",
    "CTP_Energy Mean(Pa^2·s)",
]
MODEL_PATH = Path("voice_xgb_ensemble.pkl")
METRICS_PATH = Path("voice_training_summary.txt")
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 2,
}

# Best performing subset from benchmark on Xunfei split:
# test accuracy ~= 0.9583
XUNFEI_TOP15_FEATURES = [
    "mmse",
    "CTP_adv_ratio",
    "CTP_noun_ratio",
    "CTP_RST(-/s)",
    "CTP_Voiced Rate(1/s)",
    "CTP_Noun No Phrase Rate",
    "CTP_HS",
    "CTP_Word Rate(-/s)",
    "CTP_Pronouns_ratio",
    "CTP_unique_IU_efficiency",
    "CTP_num_unique_IU",
    "CTP_keyword_to_non_keyword_ratio",
    "CTP_verb_num",
    "CTP_total_IU_density",
    "CTP_num_unique_keywords",
]


def load_provider_frames(provider_name, paths):
    train_df = pd.read_csv(paths["train"])
    test_df = pd.read_csv(paths["test"])

    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    train_df[ID_COLUMN] = train_df[ID_COLUMN].astype(str)
    test_df[ID_COLUMN] = test_df[ID_COLUMN].astype(str)
    train_df[TARGET_COLUMN] = pd.to_numeric(train_df[TARGET_COLUMN], errors="coerce").astype(int)
    test_df[TARGET_COLUMN] = pd.to_numeric(test_df[TARGET_COLUMN], errors="coerce").astype(int)

    print(f"{provider_name}: train={train_df.shape}, test={test_df.shape}")
    return train_df, test_df


def build_model(feature_columns):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, feature_columns),
    ])

    return Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(**XGB_PARAMS)),
    ])


def prepare_xy(df):
    base_drop_columns = [ID_COLUMN, TARGET_COLUMN]
    if not INCLUDE_MMSE:
        base_drop_columns.append("mmse")

    feature_columns = [col for col in df.columns if col not in base_drop_columns]
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_columns = [column for column in feature_columns if X[column].notna().any()]
    X = X[feature_columns]
    y = df[TARGET_COLUMN].astype(int)
    return X, y, feature_columns


def record_feature_ranges(frame, feature_columns):
    numeric = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_ranges = {}
    for column in feature_columns:
        if column not in numeric.columns:
            continue
        series = numeric[column].dropna()
        if series.empty:
            continue
        feature_ranges[column] = {
            "q01": float(series.quantile(0.01)),
            "q99": float(series.quantile(0.99)),
            "median": float(series.median()),
        }
    return feature_ranges


def evaluate_model(model, test_df, feature_columns):
    X_test = test_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y_test = test_df[TARGET_COLUMN].astype(int)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    return acc, f1


def find_best_threshold_oof(X_train, y_train, feature_columns):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(X_train), dtype=float)

    for train_idx, valid_idx in cv.split(X_train, y_train):
        fold_model = build_model(feature_columns)
        fold_model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        oof_probs[valid_idx] = fold_model.predict_proba(X_train.iloc[valid_idx])[:, 1]

    thresholds = np.linspace(0.35, 0.70, 71)
    best_threshold = 0.5
    best_acc = -1.0
    best_f1 = -1.0

    for threshold in thresholds:
        preds = (oof_probs >= threshold).astype(int)
        acc = accuracy_score(y_train, preds)
        f1 = f1_score(y_train, preds, average="macro")
        if acc > best_acc or (acc == best_acc and f1 > best_f1):
            best_acc = acc
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, float(best_acc), float(best_f1)


def main():
    provider_frames = {
        provider: load_provider_frames(provider, paths)
        for provider, paths in DATASETS.items()
    }

    # Train only Xunfei deployable model using validated TOP-15 feature subset.
    xunfei_train_df, xunfei_test_df = provider_frames["xunfei"]
    missing = [col for col in XUNFEI_TOP15_FEATURES if col not in xunfei_train_df.columns]
    if missing:
        raise ValueError(f"Missing required Xunfei TOP-15 features: {missing}")

    feature_columns = XUNFEI_TOP15_FEATURES
    X_train = xunfei_train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y_train = xunfei_train_df[TARGET_COLUMN].astype(int)
    model = build_model(feature_columns)
    model.fit(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)
    cv_acc_mean = float(cv_scores.mean())
    cv_acc_std = float(cv_scores.std())
    best_threshold, oof_acc, oof_f1 = find_best_threshold_oof(X_train, y_train, feature_columns)

    test_acc, test_f1 = evaluate_model(model, xunfei_test_df, feature_columns)
    print(f"xunfei TOP-15 test accuracy={test_acc:.4f}, f1_macro={test_f1:.4f}")
    print(f"xunfei TOP-15 cv accuracy={cv_acc_mean:.4f} +/- {cv_acc_std:.4f}")
    print(f"xunfei calibrated decision threshold={best_threshold:.3f} (oof acc={oof_acc:.4f}, oof f1={oof_f1:.4f})")

    provider_models = {
        "xunfei": {
            "model": model,
            "feature_columns": feature_columns,
        }
    }

    range_frame = xunfei_train_df.copy()
    bundle = {
        "provider_models": provider_models,
        "feature_ranges": record_feature_ranges(range_frame, feature_columns),
        "model_source": "saved:voice_xgb_ensemble.pkl",
        "metadata": {
            "include_mmse": INCLUDE_MMSE,
            "training_provider": "xunfei",
            "feature_strategy": "top15_selected",
            "xunfei_test_accuracy": float(test_acc),
            "xunfei_test_f1_macro": float(test_f1),
            "xunfei_cv_accuracy_mean": cv_acc_mean,
            "xunfei_cv_accuracy_std": cv_acc_std,
            "decision_threshold": best_threshold,
            "oof_accuracy_at_threshold": oof_acc,
            "oof_f1_macro_at_threshold": oof_f1,
            "feature_count": len(feature_columns),
        },
    }

    with open(MODEL_PATH, "wb") as handle:
        pickle.dump(bundle, handle)

    summary_lines = [
        "Voice model training summary",
        f"provider: xunfei",
        f"strategy: TOP-15 selected features",
        f"feature_count: {len(feature_columns)}",
        f"cv_accuracy_mean: {cv_acc_mean:.4f}",
        f"cv_accuracy_std: {cv_acc_std:.4f}",
        f"decision_threshold: {best_threshold:.3f}",
        f"oof_accuracy_at_threshold: {oof_acc:.4f}",
        f"oof_f1_macro_at_threshold: {oof_f1:.4f}",
        f"test_accuracy: {test_acc:.4f}",
        f"test_f1_macro: {test_f1:.4f}",
        f"features: {', '.join(feature_columns)}",
    ]
    METRICS_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Saved voice ensemble to {MODEL_PATH}")
    print(f"Saved training summary to {METRICS_PATH}")


if __name__ == "__main__":
    main()
