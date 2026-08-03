"""
ML-01: Train a day-ahead air-quality forecaster.

Predicts the US AQI 24 hours from now, using the recent history of AQI,
pollutants, and weather. Uses a time-ordered split (train on the past, test on
the most recent slice) so the score reflects real forecasting, not leakage.
Compares against a "persistence" baseline (assume AQI won't change) so the
number means something.

Setup:  pip install pandas scikit-learn joblib
Run:    python train_forecast.py            # 24h-ahead
        python train_forecast.py --horizon 6

Needs data/airquality.csv -- run backfill_history.py first for a real dataset.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data", "airquality.csv")
MODEL_OUT = os.path.join(HERE, "aqi_forecaster.joblib")

BASE_COLS = [
    "us_aqi", "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
    "sulphur_dioxide", "ozone", "temperature_2m", "relative_humidity_2m",
    "wind_speed_10m", "precipitation",
]
LAGS = [1, 3, 6, 12, 24]


def build_features(df, horizon):
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])

    # time-of-day / week signal (cyclical)
    hour = df["time"].dt.hour
    dow = df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    feat_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
    for col in BASE_COLS:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        feat_cols.append(col)
        for lag in LAGS:
            name = f"{col}_lag{lag}"
            df[name] = df[col].shift(lag)
            feat_cols.append(name)

    # target: AQI `horizon` hours into the future
    df["target"] = df["us_aqi"].shift(-horizon)
    df = df.dropna(subset=feat_cols + ["target"]).reset_index(drop=True)
    return df, feat_cols


def main(horizon):
    if not os.path.exists(DATA):
        raise SystemExit("No data/airquality.csv -- run backfill_history.py first.")
    raw = pd.read_csv(DATA)
    df, feat_cols = build_features(raw, horizon)
    if len(df) < 200:
        raise SystemExit(f"Only {len(df)} usable rows -- backfill more history first.")

    X = df[feat_cols].values
    y = df["target"].values

    # time-ordered split: train on the older 80%, test on the most recent 20%
    cut = int(len(df) * 0.8)
    X_tr, X_te = X[:cut], X[cut:]
    y_tr, y_te = y[:cut], y[cut:]

    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                          max_depth=None, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    # persistence baseline: "AQI in `horizon`h = AQI now"
    now_idx = feat_cols.index("us_aqi")
    baseline = X_te[:, now_idx]

    mae = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    r2 = r2_score(y_te, pred)
    base_mae = mean_absolute_error(y_te, baseline)
    lift = (base_mae - mae) / base_mae * 100

    print("\n" + "=" * 56)
    print(f"Day-ahead AQI forecast  |  horizon = {horizon}h")
    print(f"rows: {len(df)}   train: {len(X_tr)}   test: {len(X_te)}")
    print("-" * 56)
    print(f"  Model    MAE : {mae:6.2f} AQI")
    print(f"  Model    RMSE: {rmse:6.2f} AQI")
    print(f"  Model    R^2 : {r2:6.3f}")
    print(f"  Baseline MAE : {base_mae:6.2f} AQI  (persistence)")
    print(f"  -> model beats baseline by {lift:.1f}%")
    print("=" * 56)

    try:
        import joblib
        joblib.dump({"model": model, "features": feat_cols, "horizon": horizon}, MODEL_OUT)
        print(f"saved -> {MODEL_OUT}")
    except ImportError:
        print("(pip install joblib to save the model for deployment)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=24, help="hours ahead to forecast")
    main(parser.parse_args().horizon)
