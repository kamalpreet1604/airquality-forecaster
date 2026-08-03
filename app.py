"""
ML-01: Air-quality forecaster -- live Streamlit app.

Loads the trained model (aqi_forecaster.joblib), reads the collected history,
and shows: current AQI, the forecast N hours ahead, and a recent-history chart.
This is the deployable face of the project -- the thing you put a URL on.

Setup:  pip install streamlit pandas numpy scikit-learn joblib
Run:    streamlit run app.py
Deploy: push to GitHub, then deploy free at https://share.streamlit.io
"""
import os

import numpy as np
import pandas as pd

from train_forecast import BASE_COLS, LAGS  # reuse the exact feature recipe

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data", "airquality.csv")
MODEL = os.path.join(HERE, "aqi_forecaster.joblib")


def load_bundle():
    import joblib
    return joblib.load(MODEL)


def make_features(df):
    """Rebuild the same features train_forecast used, WITHOUT needing a target."""
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    hour, dow = df["time"].dt.hour, df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    for col in BASE_COLS:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def forecast_latest(bundle, df):
    """Predict AQI `horizon` hours after the most recent complete row."""
    feats, model, horizon = bundle["features"], bundle["model"], bundle["horizon"]
    fdf = make_features(df).dropna(subset=feats)
    if fdf.empty:
        return None
    last = fdf.iloc[-1]
    pred = float(model.predict(last[feats].values.reshape(1, -1))[0])
    now_time = last["time"]
    return {
        "now_time": now_time,
        "now_aqi": float(last["us_aqi"]),
        "pred_time": now_time + pd.Timedelta(hours=horizon),
        "pred_aqi": pred,
        "horizon": horizon,
    }


def aqi_band(v):
    for hi, label in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy (sensitive)"),
                      (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= hi:
            return label
    return "Hazardous"


if __name__ == "__main__":
    import streamlit as st

    st.set_page_config(page_title="Air-Quality Forecaster", page_icon="🌫️")
    st.title("🌫️ Air-Quality Forecaster")
    st.caption("Predicts the US AQI hours ahead from a year of hourly history. ML·01.")

    if not os.path.exists(MODEL):
        st.error("Model not found. Run `python train_forecast.py` first.")
        st.stop()
    if not os.path.exists(DATA):
        st.error("No data yet. Run `python backfill_history.py` first.")
        st.stop()

    bundle = load_bundle()
    df = pd.read_csv(DATA)
    result = forecast_latest(bundle, df)

    if result is None:
        st.warning("Not enough history to build features yet.")
        st.stop()

    c1, c2 = st.columns(2)
    c1.metric("AQI now", f"{result['now_aqi']:.0f}", aqi_band(result["now_aqi"]))
    delta = result["pred_aqi"] - result["now_aqi"]
    c2.metric(f"Forecast (+{result['horizon']}h)", f"{result['pred_aqi']:.0f}",
              f"{delta:+.0f} vs now", delta_color="inverse")
    st.caption(f"Latest reading: {result['now_time']:%Y-%m-%d %H:%M}  "
               f"→  forecast for {result['pred_time']:%Y-%m-%d %H:%M}")

    st.subheader("Recent AQI")
    recent = df.copy()
    recent["time"] = pd.to_datetime(recent["time"])
    recent = recent.set_index("time")["us_aqi"].tail(168)  # last 7 days
    st.line_chart(recent)

    with st.expander("How this works"):
        st.write(
            "A HistGradientBoosting model was trained on ~8,900 hourly rows "
            "(pollutants + weather + time features). On held-out recent data it "
            "hits R² 0.96 / MAE 23 AQI at a 6-hour horizon, beating a "
            "'assume no change' baseline by ~40%."
        )
