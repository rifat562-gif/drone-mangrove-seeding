"""
Download real Sentinel-2 images of the two sites, to map where seeds can be planted.

Run this on YOUR PC (it needs normal internet; my workspace cannot reach these servers):
    pip install pystac-client rasterio numpy
    python fetch_sites.py

What it does, for Chakaria and Nijhum Dwip:
  1. searches the free Sentinel-2 archive (Element84 Earth Search, no account needed) for
     clear dry-season images (November to March, 2023 to 2026);
  2. measures how much of each image is water, and keeps the image with the LEAST water
     (lowest tide) and the one with the MOST water (highest tide);
  3. downloads green, red, near-infrared, SWIR and the scene class layer for a small box
     around the site, for both images;
  4. counts, for every pixel, how often it was water across ALL clear images. Pixels that
     are flooded more often lie lower on the mudflat (a standard way to estimate mudflat
     height from satellites), which tells where in the tidal zone a seed would sit.
Mudflat that is water at high tide but dry at low tide is the intertidal zone, where
mangrove seeds can be planted.

Output: a folder site_images/ with one .npz file per site and tide state (about 5 to 30 MB
in total) and a small preview .png. Upload the whole site_images folder (or zip it) to me.
Takes about 5 to 15 minutes. If it stops, just run it again (finished files are skipped).
"""
import json
import os
import sys
import time

import numpy as np

BOXES = {   # lon_min, lat_min, lon_max, lat_max
    # Chakaria Sundarbans coast (Badarkhali and Moheshkhali channel area), 21.58-21.80 N
    "chakaria": (91.90, 21.58, 92.05, 21.80),
    # Nijhum Dwip island and its southern mudflats
    "nijhum_dwip": (90.93, 21.95, 91.10, 22.12),
}
DATES = ["2023-11-01/2024-03-31", "2024-11-01/2025-03-31", "2025-11-01/2026-03-31"]
STAC = "https://earth-search.aws.element84.com/v1"
BANDS = {"green": "B03", "red": "B04", "nir": "B08", "swir16": "B11", "scl": "SCL"}
OUT = "site_images"


def search(box):
    from pystac_client import Client
    cat = Client.open(STAC)
    items = []
    for d in DATES:
        for attempt in range(3):
            try:
                s = cat.search(collections=["sentinel-2-l2a"], bbox=box, datetime=d,
                               query={"eo:cloud_cover": {"lt": 15}}, max_items=200)
                items += list(s.items())
                break
            except Exception as e:
                print("   search failed, retrying:", e)
                time.sleep(10)
    # one tile per day is enough; keep the tile covering most of the box
    return items


def read_band(href, box, out_shape=None):
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(href) as src:
            b = transform_bounds("EPSG:4326", src.crs, *box)
            win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
            kw = {}
            if out_shape is not None:
                kw = dict(out_shape=out_shape)
            data = src.read(1, window=win, boundless=True, fill_value=0, **kw)
            tr = src.window_transform(win)
            return data, tr, src.crs.to_string()


def water_fraction(item, box):
    """From a coarse read of the scene class layer: share of the box with data, and, of the
    pixels with data, the share of water and of cloud or shadow."""
    scl, _, _ = read_band(item.assets["scl"].href, box, out_shape=(120, 90))
    valid = scl > 0
    v = float(valid.mean())
    if v == 0:
        return 0.0, 0.0, 1.0
    bad = np.isin(scl, [1, 3, 8, 9, 10]) & valid
    return v, float((scl == 6).sum() / valid.sum()), float(bad.sum() / valid.sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    for site, box in BOXES.items():
        meta_path = os.path.join(OUT, f"{site}_scenes.json")
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
        else:
            print(f"{site}: searching Sentinel-2 ...", flush=True)
            items = search(box)
            print(f"   {len(items)} candidate images, checking water and cloud in the box ...")
            scored, why = [], {"error": 0, "outside the box": 0, "cloudy": 0}
            for it in items:
                try:
                    v, w, b = water_fraction(it, box)
                except Exception as e:
                    why["error"] += 1
                    if why["error"] <= 3:
                        print("   could not read", it.id, ":", e)
                    continue
                if v < 0.5:
                    why["outside the box"] += 1
                    continue
                if b > 0.10:
                    why["cloudy"] += 1
                    continue
                scored.append(dict(id=it.id, datetime=it.datetime.isoformat(), cover=v,
                                   water=w, bad=b, assets={k: it.assets[k].href for k in BANDS}))
                print(f"   {it.id}: covers {100 * v:.0f}% of box, water {100 * w:.1f}%, "
                      f"cloud/shadow {100 * b:.1f}%", flush=True)
            print(f"   usable {len(scored)}, skipped: {why}")
            if len(scored) < 2:
                sys.exit(f"Not enough clear images for {site}. Send Claude a screenshot of this.")
            # tide extremes: prefer images that cover nearly all of the box
            full = [s_ for s_ in scored if s_["cover"] >= 0.9] or scored
            full.sort(key=lambda s_: s_["water"])
            meta = dict(box=box, low_tide=full[0], high_tide=full[-1], all=scored)
            json.dump(meta, open(meta_path, "w"), indent=1)
        for state in ("low_tide", "high_tide"):
            path = os.path.join(OUT, f"{site}_{state}.npz")
            if os.path.exists(path):
                continue
            sc = meta[state]
            print(f"{site}: downloading {state} image {sc['id']} ({sc['datetime']}) ...", flush=True)
            arrays, ref = {}, None
            for k in BANDS:
                for attempt in range(3):
                    try:
                        shape = None if ref is None else ref[0].shape
                        data, tr, crs = read_band(sc["assets"][k], box, out_shape=shape)
                        break
                    except Exception as e:
                        print("   retry", k, e)
                        time.sleep(10)
                else:
                    sys.exit("Download failed. Run the script again later.")
                if ref is None:
                    ref = (data, tr, crs)            # first band (10 m) sets the grid
                arrays[BANDS[k]] = data
            t = ref[1]
            np.savez_compressed(path, **arrays, transform=np.array([t.a, t.b, t.c, t.d, t.e, t.f]),
                                crs=ref[2], scene=sc["id"], datetime=sc["datetime"])
            try:                                      # quick preview
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                rgb = np.dstack([arrays["B08"], arrays["B04"], arrays["B03"]]).astype(float)  # false colour
                rgb = np.clip(rgb / np.percentile(rgb, 98), 0, 1)
                plt.imsave(path.replace(".npz", ".png"), rgb)
            except Exception:
                pass

        freq_path = os.path.join(OUT, f"{site}_inundation.npz")
        if not os.path.exists(freq_path):
            ref = np.load(os.path.join(OUT, f"{site}_low_tide.npz"))
            shape = ref["B03"].shape
            water = np.zeros(shape, np.uint16)
            valid = np.zeros(shape, np.uint16)
            scenes = meta["all"]
            print(f"{site}: counting water in {len(scenes)} clear images (inundation frequency) ...",
                  flush=True)
            for i, sc in enumerate(scenes, 1):
                for attempt in range(3):
                    try:
                        scl, _, _ = read_band(sc["assets"]["scl"], box, out_shape=shape)
                        break
                    except Exception as e:
                        print("   retry", sc["id"], e)
                        time.sleep(10)
                else:
                    continue
                ok = ~np.isin(scl, [0, 1, 3, 8, 9, 10])
                valid += ok
                water += ok & (scl == 6)
                if i % 10 == 0:
                    print(f"   {i}/{len(scenes)}", flush=True)
            np.savez_compressed(freq_path, water=water, valid=valid,
                                scenes=np.array([sc["id"] for sc in scenes]),
                                datetimes=np.array([sc["datetime"] for sc in scenes]))
    print(f"\nDone. Please upload the folder '{OUT}' (all files in it) to Claude.")


if __name__ == "__main__":
    main()
