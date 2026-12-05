"""
Cut the two sites out of the TPXO10-atlas v2 tide files (Egbert and Erofeeva, Oregon State).

1. From the Box folder TPXO10_atlas_v2_nc download ONLY these 11 files (about 4.9 GB) into a
   folder called tpxo (next to this script):
      h_m2_tpxo10_atlas_30_v2.nc   h_s2_tpxo10_atlas_30_v2.nc   h_n2_tpxo10_atlas_30_v2.nc
      h_k2_tpxo10_atlas_30_v2.nc   h_k1_tpxo10_atlas_30_v2.nc   h_o1_tpxo10_atlas_30_v2.nc
      h_p1_tpxo10_atlas_30_v2.nc   h_q1_tpxo10_atlas_30_v2.nc   h_m4_tpxo10_atlas_30_v2.nc
      h_ms4_tpxo10_atlas_30_v2.nc  h_mn4_tpxo10_atlas_30_v2.nc
   (h_ = water level. The u_ files are currents and are not needed. The grid file is not needed.)
2. pip install netCDF4 numpy
3. python fetch_tpxo.py
4. Send Claude the small file tpxo_sites.npz. Then you can delete the big files.

Cite: Egbert, G. D. and Erofeeva, S. Y. (2002), Efficient inverse modeling of barotropic ocean
tides, J. Atmos. Oceanic Technol. 19, 183-204; TPXO10-atlas v2.
"""
import glob
import os
import sys

import numpy as np

FOLDER = "tpxo"
OUT = "tpxo_sites.npz"
PAD = 0.3          # degrees around each site box
BOXES = {"chakaria": (91.90, 21.58, 92.05, 21.80),
         "nijhum_dwip": (90.93, 21.95, 91.10, 22.12)}


def var(ds, *names):
    for n in names:
        if n in ds.variables:
            return ds.variables[n]
    low = {k.lower(): k for k in ds.variables}
    for n in names:
        if n.lower() in low:
            return ds.variables[low[n.lower()]]
    sys.exit(f"Variable {names} not found. Variables are: {list(ds.variables)}. Tell Claude.")


def main():
    from netCDF4 import Dataset
    files = sorted(glob.glob(os.path.join(FOLDER, "h_*_tpxo10*.nc")))
    if not files:
        sys.exit(f"No h_*.nc files in the folder '{FOLDER}'. Put the downloaded files there.")
    out = {}
    cons = []
    for f in files:
        con = os.path.basename(f).split("_")[1].upper()
        with Dataset(f) as ds:
            lon = np.array(var(ds, "lon_z", "lon", "longitude")[:], float)
            lat = np.array(var(ds, "lat_z", "lat", "latitude")[:], float)
            re_v, im_v = var(ds, "hRe", "h_re"), var(ds, "hIm", "h_im")
            units = getattr(re_v, "units", "")
            lon1 = lon if lon.ndim == 1 else lon[:, 0] if lon.shape[0] == re_v.shape[0] else lon[0]
            lat1 = lat if lat.ndim == 1 else lat[0] if lat.shape[0] == re_v.shape[0] else lat[:, 0]
            lon_first = re_v.shape[0] == len(lon1)                # hRe(lon, lat) or (lat, lon)
            for site, (x0, y0, x1, y1) in BOXES.items():
                ix = np.flatnonzero((lon1 >= x0 - PAD) & (lon1 <= x1 + PAD))
                iy = np.flatnonzero((lat1 >= y0 - PAD) & (lat1 <= y1 + PAD))
                sl = (slice(ix[0], ix[-1] + 1), slice(iy[0], iy[-1] + 1)) if lon_first else \
                     (slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
                re = np.ma.filled(re_v[sl].astype(float), np.nan)
                im = np.ma.filled(im_v[sl].astype(float), np.nan)
                if lon_first:
                    re, im = re.T, im.T                             # store as (lat, lon)
                out[f"{site}_{con}_re"] = re
                out[f"{site}_{con}_im"] = im
                out[f"{site}_lon"] = lon1[ix]
                out[f"{site}_lat"] = lat1[iy]
        out[f"units_{con}"] = np.array(units)
        cons.append(con)
        print(f"   {con}: done ({units})", flush=True)
    out["constituents"] = np.array(cons)
    np.savez_compressed(OUT, **out)
    print(f"\nDone. Please send '{OUT}' ({os.path.getsize(OUT) / 1e3:.0f} KB) to Claude.")


if __name__ == "__main__":
    main()
