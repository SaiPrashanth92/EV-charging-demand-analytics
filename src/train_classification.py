import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, RandomOverSampler, SMOTE
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm._base")


def _resample_train(X_train_proc, y_train: np.ndarray, method: str):
    if method == "none":
        return X_train_proc, y_train
    if method == "ros":
        sampler = RandomOverSampler(random_state=42)
    elif method == "smote":
        sampler = SMOTE(random_state=42)
    elif method == "adasyn":
        sampler = ADASYN(random_state=42)
    else:
        raise ValueError(f"Unknown resampling method: {method}")

    try:
        return sampler.fit_resample(X_train_proc, y_train)
    except ValueError:
        fallback = SMOTE(random_state=42)
        return fallback.fit_resample(X_train_proc, y_train)


def train_classification_models(
    data_path: Path = Path("data/processed/cleaned_charging_records.csv"),
    models_dir: Path = Path("models"),
) -> dict:
    df = pd.read_csv(data_path)
    df["StartDatetime_dt"] = pd.to_datetime(df["StartDatetime"])
    df = df.sort_values("StartDatetime_dt").reset_index(drop=True)

    drop_cols = {
        "Demand",
        "UserID",
        "ChargerID",
        "StartDay",
        "StartTime",
        "EndDay",
        "EndTime",
        "StartDatetime",
        "EndDatetime",
        "StartDatetime_dt",
    }
    feature_cols = [c for c in df.columns if c not in drop_cols]

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    threshold = float(train_df["Demand"].median())
    y_train = (train_df["Demand"] >= threshold).astype(int).to_numpy()
    y_test = (test_df["Demand"] >= threshold).astype(int).to_numpy()

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    cat_cols = [
        c
        for c in feature_cols
        if pd.api.types.is_object_dtype(df[c])
        or pd.api.types.is_string_dtype(df[c])
        or isinstance(df[c].dtype, pd.CategoricalDtype)
        or c == "time_of_day"
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for c in cat_cols:
        X_train[c] = X_train[c].astype(str)
        X_test[c] = X_test[c].astype(str)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    samplers = ["none", "ros", "smote", "adasyn"]
    resampled_sets = {m: _resample_train(X_train_proc, y_train, m) for m in samplers}

    models = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": lambda: DecisionTreeClassifier(max_depth=12, random_state=42),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=16, n_jobs=-1, random_state=42
        ),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "LinearSVC_Calibrated": lambda: CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=42), cv=3
        ),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }

    results = {}
    best_key = None
    best_f1 = -1.0
    best_estimator = None
    best_sampler = "none"

    print(f"Train median Demand threshold: {threshold:.4f}", flush=True)
    for sampler_name in samplers:
        X_tr, y_tr = resampled_sets[sampler_name]
        for model_name, factory in models.items():
            clf = factory()
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_test_proc)

            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_test_proc)[:, 1]
                roc_auc = float(roc_auc_score(y_test, probs))
            else:
                roc_auc = None

            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec = float(recall_score(y_test, preds, zero_division=0))
            f1 = float(f1_score(y_test, preds, zero_division=0))

            key = f"{model_name}__{sampler_name}"
            results[key] = {
                "model": model_name,
                "sampler": sampler_name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1": f1,
                "ROC_AUC": roc_auc,
            }
            print(
                f"  [{sampler_name:6s}] {model_name:20s} | F1={f1:.4f} | Acc={acc:.4f}",
                flush=True,
            )

            if f1 > best_f1:
                best_f1 = f1
                best_key = key
                best_estimator = clf
                best_sampler = sampler_name

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "preprocessor": preprocessor,
        "classifier": best_estimator,
        "threshold": threshold,
        "sampler": best_sampler,
        "feature_cols": feature_cols,
    }
    joblib.dump(bundle, models_dir / "best_classifier.joblib")

    payload = {
        "threshold": threshold,
        "best_run": best_key,
        "best_f1": best_f1,
        "metrics": results,
    }
    with open(models_dir / "classification_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nBest classifier: {best_key} (F1={best_f1:.4f})", flush=True)
    return payload


if __name__ == "__main__":
    train_classification_models()
