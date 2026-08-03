"""
ML-01: Backfill historical air-quality + weather (one big pull).

The daily logger (collect_airquality.py) only gets ~5 days of forecast, so your
dataset starts tiny. This script pulls a long HISTORY at once -- months or years
of hourly rows -- so you can train immediately instead of waiting for data to
accumulate. Open-Meteo's air-quality archive goes back to ~2022.

    python backfill_history.py --days 365          # last 12 months
    python backfill_history.py --start 2023-01-01 --end 2023-12-31

Reuses the location config from collect_airquality.py, and writes/dedupes into
the same data/airquality.csv, so history + daily logging live in one file.
"""
import argparse
import csv
import datetime as dt
import json
import os
import urllib.parse
import urllib.request

from collect_airquality import LATITUDE, LONGITUDE, CITY, OUT

AQ_ARCHIVE = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def _get(url, params):
    query = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}?{query}", timeout=60) as resp:
        return json.loads(resp.read().decode())


def fetch_history(start, end):
    aq = _get(AQ_ARCHIVE, {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi",
        "start_date": start, "end_date": end, "timezone": "auto",
    })
    wx = _get(WX_ARCHIVE, {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
        "start_date": start, "end_date": end, "timezone": "auto",
    })
    times = aq["hourly"]["time"]
    wx_by_time = {t: idx for idx, t in enumerate(wx["hourly"]["time"])}
    rows = []
    for i, t in enumerate(times):
        row = {"time": t, "city": CITY}
        for key, values in aq["hourly"].items():
            if key != "time":
                row[key] = values[i]
        wi = wx_by_time.get(t)
        for key, values in wx["hourly"].items():
            if key != "time":
                row[key] = values[wi] if wi is not None else None
        rows.append(row)
    return rows


def append_dedup(rows):
    if not rows:
        print("No rows returned.")
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = set()
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add(r["time"])
    new = [r for r in rows if r["time"] not in seen]
    if not new:
        print("Nothing new to add (already have this range).")
        return
    fields = list(rows[0].keys())
    write_header = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(new)
    print(f"Added {len(new)} historical rows -> {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=365, help="pull the last N days")
    parser.add_argument("--start", help="YYYY-MM-DD (overrides --days)")
    parser.add_argument("--end", help="YYYY-MM-DD")
    args = parser.parse_args()

    if args.start:
        start, end = args.start, (args.end or dt.date.today().isoformat())
    else:
        end = dt.date.today() - dt.timedelta(days=5)   # archive lags a few days
        start = (end - dt.timedelta(days=args.days)).isoformat()
        end = end.isoformat()

    if CITY == "PLACEHOLDER_CITY":
        print("Note: using placeholder location (New Delhi). Edit collect_airquality.py for your city.")
    print(f"Pulling history {start} -> {end} ...")
    append_dedup(fetch_history(start, end))
