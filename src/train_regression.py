import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


def train_regression_models(
    data_path: Path = Path("data/processed/cleaned_charging_records.csv"),
    models_dir: Path = Path("models"),
) -> dict:
    df = pd.read_csv(data_path)
    df["StartDatetime_dt"] = pd.to_datetime(df["StartDatetime"])
    df = df.sort_values("StartDatetime_dt").reset_index(drop=True)

    target_col = "Demand"
    drop_cols = {
        target_col,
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

    # Chronological 80/20 split to prevent temporal leakage
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y_train = train_df[target_col].copy()
    y_test = test_df[target_col].copy()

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

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=16, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_pipeline = None

    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        results[name] = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        print(f"{name:16s} | MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipeline = pipe

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, models_dir / "best_regressor.joblib")

    payload = {"best_model": best_name, "metrics": results}
    with open(models_dir / "regression_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nBest regressor: {best_name} (RMSE={best_rmse:.4f})")
    return payload


if __name__ == "__main__":
    train_regression_models()
