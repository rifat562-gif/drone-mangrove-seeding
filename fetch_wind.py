"""
Fetch real hourly wind (ERA5 reanalysis, via the free Open-Meteo archive API, no key)
for candidate mangrove planting sites on Bangladesh's coast, and summarise the
planting season (June to September, daylight hours 06:00-18:00 local).

Version 2: avoids the "429 Too Many Requests" error.
    - downloads one planting season (June to September) per year, with a short pause
    - if the service still says "too many requests", waits and tries again
    - reuses any wind_hourly_<site>.csv already in the folder, so finished sites
      are not downloaded again

Run on your own PC (needs internet):
    pip install pandas requests
    python fetch_wind.py

Outputs:
    wind_hourly_<site>.csv    raw hourly data
    wind_season_summary.csv   per site and month: mean, median, 90th percentile,
                              mean gust, gust factor, at 10 m and converted to 5 m
Then use the July median (10 m) of your chosen site as WIND in planner_v2.py,
and the 90th percentile as the "strong wind" case.

Coordinates are approximate; move them onto the exact mudflat you plan to use.
"""

import math
import os
import time
import requests
import pandas as pd

SITES = {
    "chakaria": (21.70, 92.00),
    "teknaf": (20.90, 92.30),
    "nijhum_dwip_hatiya": (22.00, 91.00),
    "char_kukri_mukri_bhola": (21.90, 90.60),
    "kuakata": (21.80, 90.10),
}
YEARS = range(1995, 2025)
SEASON_MONTHS = [6, 7, 8, 9]
PAUSE_S = 3                                  # pause between requests
Z0 = 0.005                                   # m, mud flats (WMO CIMO Guide)
TO_5M = math.log(5 / Z0) / math.log(10 / Z0)  # log-law factor from 10 m to 5 m
URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_range(lat, lon, start, end):
    params = dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                  hourly="wind_speed_10m,wind_direction_10m,wind_gusts_10m",
                  wind_speed_unit="ms", models="era5", timezone="Asia/Dhaka")
    for attempt, wait in enumerate([65, 120, 240, 480, 900]):
        r = requests.get(URL, params=params, timeout=120)
        if r.status_code == 429:
            print(f"    service busy, waiting {wait} s (try {attempt + 1}/5)")
            time.sleep(wait)
            continue
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        return df
    raise RuntimeError("Still blocked after 5 tries. Run the script again later; "
                       "finished sites are kept.")


def get_site(name, lat, lon):
    path = f"wind_hourly_{name}.csv"
    if os.path.exists(path):
        print(f"{name}: using saved {path}")
        df = pd.read_csv(path)
        df["time"] = pd.to_datetime(df["time"])
        return df
    print(f"{name}: downloading {len(YEARS)} seasons ...")
    parts = []
    for y in YEARS:
        parts.append(fetch_range(lat, lon, f"{y}-06-01", f"{y}-09-30"))
        print(f"    {y} done")
        time.sleep(PAUSE_S)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(path, index=False)
    return df


def main():
    rows = []
    for name, (lat, lon) in SITES.items():
        df = get_site(name, lat, lon)
        season = df[df["time"].dt.year.isin(YEARS) &
                    df["time"].dt.month.isin(SEASON_MONTHS) &
                    df["time"].dt.hour.between(6, 18)].dropna()
        for month, g in season.groupby(season["time"].dt.month):
            ws, gust = g["wind_speed_10m"], g["wind_gusts_10m"]
            rows.append(dict(
                site=name, month=month,
                mean_10m=round(ws.mean(), 2), median_10m=round(ws.median(), 2),
                p90_10m=round(ws.quantile(0.9), 2),
                mean_gust_10m=round(gust.mean(), 2),
                gust_factor=round((gust / ws.clip(lower=0.5)).median(), 2),
                mean_5m=round(ws.mean() * TO_5M, 2),
                p90_5m=round(ws.quantile(0.9) * TO_5M, 2),
                hours=len(g)))
    out = pd.DataFrame(rows)
    out.to_csv("wind_season_summary.csv", index=False)
    print(out.to_string(index=False))
    print("\nSaved wind_season_summary.csv")


if __name__ == "__main__":
    main()
