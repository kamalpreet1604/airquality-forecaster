# Air-Quality Forecaster 🌫️

Predicts the **US Air Quality Index (AQI) several hours ahead** from a year of
hourly pollutant + weather data. Built end-to-end: live data → trained model →
Streamlit demo.

## Result (held-out test data)
| Horizon | R² | MAE | vs baseline |
|---|---|---|---|
| 6 hours | **0.96** | 23 AQI | −40% error vs "assume no change" |
| 24 hours | 0.61 | 80 AQI | −24% error |

Model: `HistGradientBoostingRegressor` on lag + cyclical time features.

## Data
Real data from the free **Open-Meteo** air-quality + weather APIs (no key).
`backfill_history.py` pulls a full year (~8,900 hourly rows) from the archive;
`collect_airquality.py` appends new hours daily so the dataset keeps growing.

## Run it
```bash
pip install pandas numpy scikit-learn streamlit joblib
python backfill_history.py --days 365     # fetch a year of real data
python train_forecast.py                  # train + evaluate
streamlit run app.py                      # live demo
```
Set your city's coordinates at the top of `collect_airquality.py`.

**Stack:** Python · scikit-learn · pandas · Streamlit · Open-Meteo API
