"""
How well do REAL PX4 multicopters follow their planned path? Real flight logs from the public
PX4 Flight Review database (review.px4.io), measured the same way as our simulator flights.

Run on YOUR PC (my workspace cannot reach review.px4.io):
    pip install requests pyulog numpy
    python fetch_px4logs.py

It downloads the list of public logs, keeps REAL (not simulated) quadcopter/hexacopter flights
that flew an auto mission or offboard, downloads them one at a time (each 5 to 100 MB, deleted
after reading), and for each flight measures, while the drone flies at 3 to 8 m/s:
    position error = distance between where the controller wanted the drone and where it was
    speed error    = difference between wanted and actual velocity
separately for straight flight (planned acceleration < 0.5 m/s^2) and manoeuvres (> 1 m/s^2).
It stops after 40 usable flights. Output: px4_real_tracking.csv (small). Send that to Claude.
Takes about 30 to 90 minutes depending on your internet. If it stops, run it again: finished
flights are kept.
"""
import csv
import json
import os
import random
import sys
import time

import numpy as np

DB = "https://review.px4.io/dbinfo"
DL = "https://review.px4.io/download?log={}"
OUT = "px4_real_tracking.csv"
WANT = 40
MODES = {3, 14}          # nav_state: AUTO_MISSION, OFFBOARD


def track_metrics(path):
    """Tracking errors from one ULog file (also used on our own simulator logs)."""
    from pyulog import ULog
    u = ULog(path, ["vehicle_local_position", "vehicle_local_position_setpoint",
                    "trajectory_setpoint", "vehicle_status", "wind", "wind_estimate"])
    d = {m.name: m.data for m in u.data_list if m.multi_id == 0}
    if "vehicle_local_position" not in d:
        return None
    lp = d["vehicle_local_position"]
    if "vehicle_local_position_setpoint" in d:
        sp = d["vehicle_local_position_setpoint"]
        sx, sy, svx, svy = sp["x"], sp["y"], sp["vx"], sp["vy"]
        sax, say = sp.get("acceleration[0]", sp.get("acc_x")), sp.get("acceleration[1]", sp.get("acc_y"))
    elif "trajectory_setpoint" in d:
        sp = d["trajectory_setpoint"]
        sx, sy = sp["position[0]"], sp["position[1]"]
        svx, svy = sp["velocity[0]"], sp["velocity[1]"]
        sax, say = sp["acceleration[0]"], sp["acceleration[1]"]
    else:
        return None
    if sax is None:
        return None
    ts = sp["timestamp"] / 1e6
    t = lp["timestamp"] / 1e6
    x = np.interp(ts, t, lp["x"])
    y = np.interp(ts, t, lp["y"])
    vx = np.interp(ts, t, lp["vx"])
    vy = np.interp(ts, t, lp["vy"])
    ok = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(svx) & np.isfinite(svy) & np.isfinite(sax)
    if "vehicle_status" in d:
        st = d["vehicle_status"]
        idx = np.clip(np.searchsorted(st["timestamp"] / 1e6, ts, side="right") - 1, 0, None)
        ok &= np.isin(st["nav_state"][idx], list(MODES))
    spd = np.hypot(svx, svy)
    ok &= (spd >= 3.0) & (spd <= 8.0)
    if ok.sum() < 200:
        return None
    pe = np.hypot(x - sx, y - sy)[ok]
    ve = np.hypot(vx - svx, vy - svy)[ok]
    acc = np.hypot(sax, say)[ok]
    straight, man = acc < 0.5, acc > 1.0
    out = dict(samples=int(ok.sum()), speed_med=float(np.median(spd[ok])),
               pos_err_med=float(np.median(pe)), pos_err_p95=float(np.percentile(pe, 95)),
               vel_err_med=float(np.median(ve)), vel_err_p95=float(np.percentile(ve, 95)))
    for name, m in (("straight", straight), ("manoeuvre", man)):
        out[f"pos_err_med_{name}"] = float(np.median(pe[m])) if m.sum() > 20 else np.nan
        out[f"vel_err_med_{name}"] = float(np.median(ve[m])) if m.sum() > 20 else np.nan
        out[f"share_{name}"] = float(m.mean())
    for wn in ("wind", "wind_estimate"):
        if wn in d and "windspeed_north" in d[wn]:
            w = np.hypot(d[wn]["windspeed_north"], d[wn]["windspeed_east"])
            out["wind_med"] = float(np.median(w))
            break
    else:
        out["wind_med"] = np.nan
    out["hw"] = u.msg_info_dict.get("ver_hw", "")
    out["sw"] = u.msg_info_dict.get("ver_sw_release", u.msg_info_dict.get("ver_sw", ""))
    return out


def candidates():
    import requests
    cache = "px4_dbinfo.json"
    if not os.path.exists(cache):
        print("Downloading the list of public PX4 logs (can be large) ...", flush=True)
        r = requests.get(DB, timeout=600)
        r.raise_for_status()
        open(cache, "w").write(r.text)
    db = json.load(open(cache))
    good = []
    for e in db:
        mav = str(e.get("mav_type", "")).lower()
        hw = str(e.get("sys_hw", "")).upper()
        modes = set(e.get("flight_modes", []) or [])
        dur = float(e.get("duration_s", 0) or 0)
        if ("quad" in mav or "hexa" in mav or "octo" in mav) and "SITL" not in hw and hw \
                and modes & MODES and 120 <= dur <= 3600:
            good.append(e["log_id"])
    print(f"{len(db)} public logs, {len(good)} real multicopter flights with mission/offboard",
          flush=True)
    random.Random(7).shuffle(good)
    return good


def main():
    import requests
    done = {}
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            done[r["log_id"]] = r
    tried = set(done)
    if os.path.exists("px4_tried.txt"):
        tried |= set(open("px4_tried.txt").read().split())
    usable = sum(1 for r in done.values() if r.get("samples"))
    for lid in candidates():
        if usable >= WANT:
            break
        if lid in tried:
            continue
        open("px4_tried.txt", "a").write(lid + "\n")
        f = f"_tmp_{lid}.ulg"
        try:
            with requests.get(DL.format(lid), stream=True, timeout=120) as r:
                r.raise_for_status()
                size = int(r.headers.get("content-length", 0))
                if size > 150e6:
                    continue
                with open(f, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            m = track_metrics(f)
        except Exception as e:
            print("   skip", lid, type(e).__name__, flush=True)
            m = None
        finally:
            if os.path.exists(f):
                os.remove(f)
        if not m:
            continue
        m["log_id"] = lid
        usable += 1
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["log_id"] + [k for k in m if k != "log_id"])
            if new:
                w.writeheader()
            w.writerow(m)
        print(f"  {usable}/{WANT}: {lid[:8]}  speed {m['speed_med']:.1f} m/s  position error "
              f"{m['pos_err_med']:.2f} m  speed error {m['vel_err_med']:.2f} m/s", flush=True)
        time.sleep(1)
    print(f"\nDone. Please send '{OUT}' to Claude.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].endswith(".ulg"):
        print(track_metrics(sys.argv[1]))
    else:
        main()
