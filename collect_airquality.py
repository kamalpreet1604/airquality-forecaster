"""
ML-01: Hyperlocal air-quality + weather logger.

Pulls current air quality (Open-Meteo Air-Quality API) and weather (Open-Meteo
Forecast API) for a configured location and appends hourly rows to
data/airquality.csv. No API key required.

Run it daily (Windows Task Scheduler / cron / GitHub Actions) so your dataset
grows into something only you have. Dedupes on timestamp, so re-running is safe.

    python collect_airquality.py
"""
import csv
import json
import os
import urllib.parse
import urllib.request

# --- CONFIG: set your city here ------------------------------------------
LATITUDE = 28.6139       # PLACEHOLDER = New Delhi. Change to your city.
LONGITUDE = 77.2090
CITY = "PLACEHOLDER_CITY"
# Look up coords for your city at https://open-meteo.com/en/docs
# -------------------------------------------------------------------------

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"
OUT = os.path.join(os.path.dirname(__file__), "data", "airquality.csv")


def _get(url, params):
    query = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}?{query}", timeout=30) as resp:
        return json.loads(resp.read().decode())


def fetch_rows():
    aq = _get(AQ_URL, {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi",
        "timezone": "auto",
    })
    wx = _get(WX_URL, {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
        "timezone": "auto",
    })
    times = aq["hourly"]["time"]
    rows = []
    for i, t in enumerate(times):
        row = {"time": t, "city": CITY}
        for key, values in aq["hourly"].items():
            if key != "time":
                row[key] = values[i]
        for key, values in wx["hourly"].items():
            if key != "time" and i < len(values):
                row[key] = values[i]
        rows.append(row)
    return rows


def append_dedup(rows):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = set()
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add(r["time"])
    new = [r for r in rows if r["time"] not in seen]
    if not new:
        print("No new hours to add.")
        return
    fields = list(rows[0].keys())
    write_header = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(new)
    print(f"Added {len(new)} rows -> {OUT}")


if __name__ == "__main__":
    if CITY == "PLACEHOLDER_CITY":
        print("Heads up: still using the placeholder location (New Delhi). "
              "Edit LATITUDE/LONGITUDE/CITY at the top for your own city.")
    append_dedup(fetch_rows())
