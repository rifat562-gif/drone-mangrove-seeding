"""
Get real tide data (EOT20 global ocean tide model, DGFI-TUM, free, CC-BY) for the two sites.

Run on YOUR PC:
    pip install requests netCDF4 numpy
    python fetch_eot20.py

What it does:
  1. downloads the EOT20 archive from SEANOE (about 2 GB, one time). If it stops, run the
     script again and it continues where it stopped. You can also download it yourself in a
     browser from https://www.seanoe.org/data/00683/79489/data/85762.zip and put the zip
     file in this folder; the script will then use it.
  2. reads only the OCEAN tide files and keeps a small area around Chakaria and Nijhum Dwip.
  3. saves eot20_sites.npz (well under 1 MB). Send that one file to Claude.
After eot20_sites.npz is made you can delete the big zip.

Cite: Hart-Davis et al. (2021), EOT20: a global ocean tide model from multi-mission satellite
altimetry, Earth System Science Data 13, 3869-3884. Data: https://doi.org/10.17882/79489
"""
import io
import os
import sys
import zipfile

import numpy as np

URL = "https://www.seanoe.org/data/00683/79489/data/85762.zip"
ZIP = "85762.zip"
OUT = "eot20_sites.npz"
PAD = 0.5          # degrees around each site box
BOXES = {"chakaria": (91.90, 21.58, 92.05, 21.80),
         "nijhum_dwip": (90.93, 21.95, 91.10, 22.12)}


def download():
    """Download with automatic retry: if the connection breaks, wait and continue from
    where it stopped (the server supports resuming)."""
    import time
    import requests
    total = int(requests.head(URL, allow_redirects=True, timeout=60).headers.get("content-length", 0))
    for attempt in range(1, 301):
        have = os.path.getsize(ZIP) if os.path.exists(ZIP) else 0
        if total and have >= total:
            print("Download finished.")
            return
        print(f"Downloading EOT20: have {have / 1e9:.2f} of {total / 1e9:.2f} GB (try {attempt})",
              flush=True)
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(URL, headers=headers, stream=True, timeout=120) as r:
                r.raise_for_status()
                if have and r.status_code != 206:
                    sys.exit("The server will not resume this download. Please download the zip "
                             "in your browser (link at the top of this script) and run again.")
                done = have
                with open(ZIP, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (100 << 20) < (1 << 20):
                            print(f"   {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
        except Exception as e:
            print(f"   connection broke ({type(e).__name__}), retrying in 10 s ...", flush=True)
            time.sleep(10)
    sys.exit("Too many broken connections. Please download the zip in your browser instead.")


def pick(names, *keys):
    for k in keys:
        for n in names:
            if k in n.lower():
                return n
    return None


def main():
    if not (os.path.exists(ZIP) and zipfile.is_zipfile(ZIP)):
        download()
    from netCDF4 import Dataset
    z = zipfile.ZipFile(ZIP)
    # the archive may hold the .nc files directly or inside inner zip files
    members = {}                                       # name -> function giving the bytes
    for n in z.namelist():
        if n.lower().endswith(".nc"):
            members[n] = (lambda n=n: z.read(n))
        elif n.lower().endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(z.read(n)))
            for m in inner.namelist():
                if m.lower().endswith(".nc"):
                    members[n + "/" + m] = (lambda inner=inner, m=m: inner.read(m))
    # skip load tides and the hidden "__MACOSX/._name" helper files a Mac adds to zips
    files = [n for n in members if "load" not in n.lower() and "__macosx" not in n.lower()
             and not os.path.basename(n).startswith("._")]
    if not files:
        print("Files in the zip:")
        for n in z.namelist()[:60]:
            print("   ", n)
        sys.exit("No tide .nc files found. Send Claude a screenshot of this list.")
    print(f"{len(files)} ocean tide files, for example {files[0]}. Cutting out the two sites ...")
    out = {}
    for n in sorted(files):
        con = os.path.basename(n).split("_")[0].upper()          # e.g. M2_ocean_eot20.nc
        tmp = "_eot20_tmp.nc"                    # open from a temporary file (works everywhere)
        with open(tmp, "wb") as fh:
            fh.write(members[n]())
        with Dataset(tmp) as ds:
            v = list(ds.variables)
            lat = ds.variables[pick(v, "lat")][:].astype(float)
            lon = ds.variables[pick(v, "lon")][:].astype(float)
            amp = ds.variables[pick(v, "amp")][:]
            pha = ds.variables[pick(v, "pha")][:]
            units = getattr(ds.variables[pick(v, "amp")], "units", "")
            for site, (x0, y0, x1, y1) in BOXES.items():
                lon_q = np.where(lon > 180, lon - 360, lon)
                iy = np.flatnonzero((lat >= y0 - PAD) & (lat <= y1 + PAD))
                ix = np.flatnonzero((lon_q >= x0 - PAD) & (lon_q <= x1 + PAD))
                a = np.ma.filled(amp[np.ix_(iy, ix)].astype(float), np.nan)
                p = np.ma.filled(pha[np.ix_(iy, ix)].astype(float), np.nan)
                out[f"{site}_{con}_amp"] = a
                out[f"{site}_{con}_pha"] = p
                out[f"{site}_lat"] = lat[iy]
                out[f"{site}_lon"] = lon_q[ix]
        out[f"units_{con}"] = np.array(units)
        print("  ", con, units)
    if os.path.exists("_eot20_tmp.nc"):
        os.remove("_eot20_tmp.nc")
    out["constituents"] = np.array(sorted({k.split("_")[-2] for k in out if k.endswith("_amp")}))
    np.savez_compressed(OUT, **out)
    print(f"\nDone. Please send '{OUT}' ({os.path.getsize(OUT) / 1e3:.0f} KB) to Claude.")


if __name__ == "__main__":
    main()
