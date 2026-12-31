from pathlib import Path
import numpy as np
import pandas as pd


def get_time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def preprocess_charging_data(
    raw_path: Path = Path("data/raw/ChargingRecords.csv"),
    output_path: Path = Path("data/processed/cleaned_charging_records.csv"),
) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    # 1. Remove exact duplicates
    df = df.drop_duplicates().copy()
    after_dedup = len(df)

    # 2. Parse timestamps and filter invalid durations/order
    df["StartDatetime_dt"] = pd.to_datetime(df["StartDatetime"], errors="coerce")
    df["EndDatetime_dt"] = pd.to_datetime(df["EndDatetime"], errors="coerce")

    valid_mask = (
        df["StartDatetime_dt"].notna()
        & df["EndDatetime_dt"].notna()
        & (df["Duration"] > 0)
        & (df["EndDatetime_dt"] >= df["StartDatetime_dt"])
        & (df["Demand"] > 0)
    )
    df = df.loc[valid_mask].copy()

    # 3. Sort chronologically for leakage-safe historical features
    df = df.sort_values(["StartDatetime_dt", "ChargerID", "UserID"]).reset_index(drop=True)

    # 4. Calendar & time-of-day features
    dt = df["StartDatetime_dt"]
    df["hour"] = dt.dt.hour
    df["day"] = dt.dt.day
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["time_of_day"] = df["hour"].map(get_time_of_day)

    # 5. Leakage-safe prior usage features per ChargerID (shifted so current Demand is never leaked)
    charger_grp = df.groupby("ChargerID", sort=False)
    df["charger_prev_session_count"] = charger_grp.cumcount()
    df["charger_prev_demand_mean"] = (
        charger_grp["Demand"]
        .transform(lambda s: s.shift(1).expanding().mean())
        .fillna(df["Demand"].median())
    )
    df["charger_prev_demand_roll5"] = (
        charger_grp["Demand"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(df["Demand"].median())
    )

    # Drop helper datetime columns before saving CSV (keep ISO strings)
    df["StartDatetime"] = df["StartDatetime_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["EndDatetime"] = df["EndDatetime_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.drop(columns=["StartDatetime_dt", "EndDatetime_dt"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Initial rows: {initial_rows}")
    print(f"After deduplication: {after_dedup} (dropped {initial_rows - after_dedup})")
    print(f"Final cleaned rows: {len(df)} (dropped {after_dedup - len(df)} invalid rows)")
    print(f"Saved cleaned dataset to: {output_path}")
    return df


if __name__ == "__main__":
    preprocess_charging_data()
