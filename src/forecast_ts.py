import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    nonzero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if np.any(nonzero)
        else None
    )
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def forecast_daily_demand(
    data_path: Path = Path("data/processed/cleaned_charging_records.csv"),
    models_dir: Path = Path("models"),
    charts_dir: Path = Path("charts"),
    horizon_days: int = 30,
) -> dict:
    df = pd.read_csv(data_path)
    df["StartDatetime_dt"] = pd.to_datetime(df["StartDatetime"])

    daily = (
        df.set_index("StartDatetime_dt")["Demand"]
        .resample("D")
        .sum()
        .asfreq("D")
        .fillna(0.0)
    )

    split_idx = max(1, len(daily) - horizon_days)
    train = daily.iloc[:split_idx]
    test = daily.iloc[split_idx:]
    y_test = test.to_numpy(dtype=float)

    forecasts = {}
    metrics = {}

    # 1. Rolling 7-day moving average baseline
    ma_level = float(train.tail(7).mean())
    ma_pred = np.full(len(test), ma_level, dtype=float)
    forecasts["MovingAverage_7d"] = ma_pred.tolist()
    metrics["MovingAverage_7d"] = _metrics(y_test, ma_pred)

    # 2. Holt-Winters additive exponential smoothing (weekly seasonality)
    try:
        hw_fit = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        hw_pred = hw_fit.forecast(len(test)).to_numpy(dtype=float)
        hw_future = hw_fit.forecast(horizon_days).to_numpy(dtype=float)
        forecasts["HoltWinters_test"] = hw_pred.tolist()
        forecasts["HoltWinters_future_30d"] = hw_future.tolist()
        metrics["HoltWinters"] = _metrics(y_test, hw_pred)
    except Exception as exc:
        metrics["HoltWinters"] = {"error": str(exc)}

    # 3. Non-seasonal ARIMA(1, 1, 1)
    try:
        arima_fit = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 0, 0),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        arima_pred = arima_fit.forecast(len(test)).to_numpy(dtype=float)
        forecasts["ARIMA_1_1_1_test"] = arima_pred.tolist()
        metrics["ARIMA_1_1_1"] = _metrics(y_test, arima_pred)
    except Exception as exc:
        metrics["ARIMA_1_1_1"] = {"error": str(exc)}

    # 4. Seasonal SARIMAX(1, 1, 1)x(1, 0, 1, 7)
    try:
        sarimax_fit = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        sarimax_pred = sarimax_fit.forecast(len(test)).to_numpy(dtype=float)
        sarimax_future = sarimax_fit.forecast(horizon_days).to_numpy(dtype=float)
        forecasts["SARIMAX_test"] = sarimax_pred.tolist()
        forecasts["SARIMAX_future_30d"] = sarimax_future.tolist()
        metrics["SARIMAX"] = _metrics(y_test, sarimax_pred)
    except Exception as exc:
        metrics["SARIMAX"] = {"error": str(exc)}

    valid_models = {k: v for k, v in metrics.items() if "RMSE" in v}
    best_model = min(valid_models, key=lambda k: valid_models[k]["RMSE"])

    for name, m in metrics.items():
        if "RMSE" in m:
            mape_str = f"{m['MAPE']:.2f}%" if m["MAPE"] is not None else "N/A"
            print(
                f"{name:18s} | MAE={m['MAE']:.2f} | RMSE={m['RMSE']:.2f} | MAPE={mape_str}",
                flush=True,
            )
        else:
            print(f"{name:18s} | FAILED: {m['error']}", flush=True)

    models_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    future_dates = (
        pd.date_range(
            start=daily.index[-1] + pd.Timedelta(days=1),
            periods=horizon_days,
            freq="D",
        )
        .strftime("%Y-%m-%d")
        .tolist()
    )

    payload = {
        "horizon_days": horizon_days,
        "series_start": daily.index[0].strftime("%Y-%m-%d"),
        "series_end": daily.index[-1].strftime("%Y-%m-%d"),
        "test_dates": test.index.strftime("%Y-%m-%d").tolist(),
        "test_actual": y_test.tolist(),
        "future_dates": future_dates,
        "best_model": best_model,
        "metrics": metrics,
        "forecasts": forecasts,
    }

    with open(models_dir / "ts_forecast.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(train.tail(60).index, train.tail(60).to_numpy(), label="Train (last 60d)")
        ax.plot(test.index, y_test, label="Test Actual", linewidth=2)
        if "SARIMAX_test" in forecasts:
            ax.plot(test.index, forecasts["SARIMAX_test"], label="SARIMAX Forecast", linestyle="--")
        if "HoltWinters_test" in forecasts:
            ax.plot(test.index, forecasts["HoltWinters_test"], label="Holt-Winters Forecast", linestyle=":")
        ax.set_title("Daily EV Charging Demand Forecast (Holdout)")
        ax.set_ylabel("Total Demand")
        ax.legend()
        fig.tight_layout()
        fig.savefig(charts_dir / "ts_forecast_holdout.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass

    print(f"\nBest time-series model: {best_model}", flush=True)
    return payload


if __name__ == "__main__":
    forecast_daily_demand()
