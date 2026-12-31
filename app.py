import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_charging_records.csv"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"

st.set_page_config(
    page_title="EV Charging Demand Analytics",
    layout="wide",
)
st.title("EV Charging Demand Prediction & Usage Pattern Analysis")

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Sessions", f"{len(df):,}")
    c2.metric("Total Demand", f"{df['Demand'].sum():,.1f}")
    c3.metric("Mean Demand", f"{df['Demand'].mean():.2f}")
    c4.metric("Median Demand", f"{df['Demand'].median():.2f}")
else:
    df = None
    st.warning("Processed dataset not found at data/processed/cleaned_charging_records.csv")

tab_reg, tab_clf, tab_ts, tab_sim = st.tabs(
    ["Regression", "Classification", "Time-Series Forecast", "Live Predictor"]
)

with tab_reg:
    reg_metrics_path = MODELS_DIR / "regression_metrics.json"
    if reg_metrics_path.exists():
        reg_data = json.loads(reg_metrics_path.read_text(encoding="utf-8"))
        st.subheader(f"Best Regressor: {reg_data.get('best_model', 'N/A')}")
        reg_df = pd.DataFrame(reg_data.get("metrics", {})).T
        num_cols = reg_df.select_dtypes(include="number").columns
        st.dataframe(reg_df.style.format("{:.4f}", subset=num_cols, na_rep="N/A"), width="stretch")
    else:
        st.info("Run src/train_regression.py to populate regression metrics.")

with tab_clf:
    clf_metrics_path = MODELS_DIR / "classification_metrics.json"
    if clf_metrics_path.exists():
        clf_data = json.loads(clf_metrics_path.read_text(encoding="utf-8"))
        st.subheader(
            f"Best Classifier: {clf_data.get('best_run', 'N/A')} "
            f"(F1={clf_data.get('best_f1', 0):.4f}, Threshold={clf_data.get('threshold', 0):.4f})"
        )
        clf_df = pd.DataFrame(clf_data.get("metrics", {})).T
        num_cols = clf_df.select_dtypes(include="number").columns
        st.dataframe(clf_df.style.format("{:.4f}", subset=num_cols, na_rep="N/A"), width="stretch")
    else:
        st.info("Run src/train_classification.py to populate classification metrics.")

    fi_chart = CHARTS_DIR / "classifier_feature_importance.png"
    if fi_chart.exists():
        st.image(str(fi_chart), width="stretch")

with tab_ts:
    ts_path = MODELS_DIR / "ts_forecast.json"
    if ts_path.exists():
        ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
        st.subheader(f"Best Time-Series Model: {ts_data.get('best_model', 'N/A')}")
        ts_df = pd.DataFrame(ts_data.get("metrics", {})).T
        st.dataframe(ts_df, width="stretch")

        ts_chart = CHARTS_DIR / "ts_forecast_holdout.png"
        if ts_chart.exists():
            st.image(str(ts_chart), width="stretch")

        future_dates = ts_data.get("future_dates", [])
        ma_mae = ts_data.get("metrics", {}).get("MovingAverage_7d", {}).get("MAE")
        future_df = pd.DataFrame({
            "Date": future_dates,
            "MovingAverage_7d_MAE": [ma_mae] * len(future_dates),
        })
        if "SARIMAX_future_30d" in ts_data.get("forecasts", {}):
            future_df["SARIMAX_30d"] = ts_data["forecasts"]["SARIMAX_future_30d"]
        st.dataframe(future_df.head(10), width="stretch")
    else:
        st.info("Run src/forecast_ts.py to generate forecast artifacts.")

with tab_sim:
    clf_bundle_path = MODELS_DIR / "best_classifier.joblib"
    reg_model_path = MODELS_DIR / "best_regressor.joblib"
    if df is not None and clf_bundle_path.exists():
        bundle = joblib.load(clf_bundle_path)
        feature_cols = bundle.get("feature_cols", [])
        sample_row = df[feature_cols].iloc[[0]].copy() if feature_cols else pd.DataFrame()

        st.caption("Uses a sample row from cleaned_charging_records.csv with editable duration.")
        duration_val = st.number_input(
            "Duration (minutes)",
            min_value=1.0,
            max_value=2000.0,
            value=float(sample_row["Duration"].iloc[0]) if "Duration" in sample_row.columns else 60.0,
        )
        if "Duration" in sample_row.columns:
            sample_row["Duration"] = duration_val

        if st.button("Predict Demand"):
            if reg_model_path.exists():
                reg_model = joblib.load(reg_model_path)
                pred_demand = float(reg_model.predict(sample_row)[0])
                st.success(f"Predicted Demand: {pred_demand:.2f}")

            prep = bundle["preprocessor"]
            clf = bundle["classifier"]
            X_proc = prep.transform(sample_row)
            pred_cls = int(clf.predict(X_proc)[0])
            label = "High Demand" if pred_cls == 1 else "Normal Demand"
            st.info(f"Classification: {label} (Threshold={bundle['threshold']:.2f})")
    else:
        st.info("Train models first to enable live predictions.")
