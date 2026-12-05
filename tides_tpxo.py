"""
Real tides at the planting blocks from TPXO10-atlas v2 (Egbert and Erofeeva 2002), via pyTMD.

fetch_tpxo.py (run on the user's PC) cut the 15 water-level constituents around both sites into
site_images/tpxo_sites.npz (hRe, hIm in mm on the 1/30 degree grid). Here we take the nearest
model cell to each block and predict the tide with pyTMD (OTIS nodal corrections).
"""
import numpy as np
import xarray as xr
import pyTMD.predict

Z = "site_images/tpxo_sites.npz"
EPOCH = np.datetime64("1992-01-01T00:00:00")


def constants(site, lon, lat):
    """Complex harmonic constants (metres) at the model cell nearest to (lon, lat)."""
    z = np.load(Z)
    la, lo = z[f"{site}_lat"], z[f"{site}_lon"]
    cons = sorted(set(str(c) for c in z["constituents"]))
    m2 = z[f"{site}_M2_re"]
    ok = np.isfinite(m2) & (m2 != 0)
    jj, ii = np.meshgrid(lo, la)
    d = np.hypot((jj - lon) * np.cos(np.radians(lat)), ii - lat)
    d[~ok] = np.inf
    i, j = np.unravel_index(np.argmin(d), d.shape)
    hc = {c.lower(): complex(z[f"{site}_{c}_re"][i, j], z[f"{site}_{c}_im"][i, j]) / 1000.0
          for c in cons}
    return hc, (float(lo[j]), float(la[i])), float(d[i, j] * 111.0)


def predict(hc, times):
    """Tide height (m) at numpy datetime64 times."""
    t = (np.asarray(times, "datetime64[s]") - EPOCH) / np.timedelta64(1, "D")
    ds = xr.Dataset({c: xr.DataArray(v) for c, v in hc.items()})
    return np.asarray(pyTMD.predict.time_series(t, ds, corrections="OTIS"), float)


def summary():
    """Tidal ranges at the blocks, and whether Sentinel-2 samples the tide fairly (the
    flooding-frequency method assumes the overpass times hit random tide levels)."""
    import csv
    import json
    from scipy import stats
    blocks = {"chakaria": (91.995, 21.60), "nijhum_dwip": (91.06, 22.05)}
    rows = []
    for s, (lo, la) in blocks.items():
        hc, cell, dkm = constants(s, lo, la)
        t = np.arange(np.datetime64("2024-01-01"), np.datetime64("2026-01-01"), np.timedelta64(10, "m"))
        y = predict(hc, t)
        d = y.reshape(-1, 144)
        rng = d.max(1) - d.min(1)
        sc = json.load(open(f"site_images/{s}_scenes.json"))["all"]
        ts = np.array([np.datetime64(x["datetime"][:19]) for x in sc])
        hs = predict(hc, ts)
        q = np.searchsorted(np.sort(y), hs) / len(y)          # tide percentile at each image
        ks = stats.kstest(q, "uniform")
        rows.append(dict(site=s, model_cell_lon=round(cell[0], 4), model_cell_lat=round(cell[1], 4),
                         cell_to_block_km=round(dkm, 1), M2_amp_m=round(abs(hc["m2"]), 3),
                         S2_amp_m=round(abs(hc["s2"]), 3),
                         mean_daily_range_m=round(float(rng.mean()), 2),
                         spring_range_m=round(float(np.percentile(rng, 95)), 2),
                         neap_range_m=round(float(np.percentile(rng, 5)), 2),
                         images=len(sc), image_tide_percentile_mean=round(float(q.mean()), 3),
                         ks_uniform_p=round(float(ks.pvalue), 3)))
        print(rows[-1])
    with open("tide_tpxo_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    summary()
