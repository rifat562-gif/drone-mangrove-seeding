"""
Real planting blocks from Sentinel-2 (files made by fetch_sites.py on the user's PC), and the
planners run on them.

Mapping (all from free Sentinel-2 L2A, 10 m):
  flooding   share of all clear images (53 to 113 per site) in which the pixel is water
             (Sentinel-2 scene class), from fetch_sites.py step 4
  intertidal flooded in 5% to 95% of images (sometimes wet, sometimes dry)
  vegetation NDVI > 0.3 in the low- or high-tide image (existing mangrove or land plants)
             Mangroves grow in the upper intertidal zone (roughly above mean sea level), so a
             seed microsite must be flooded in about 10% to 50% of images (Sentinel-2 passes
             at a fixed clock time, which samples the semi-diurnal tide at random phases, so
             the share of wet images estimates the share of time a spot is under water).
  suitable   intertidal, not vegetated, flooding in [FLOOD_LO, FLOOD_HI]
Blocks: the 100 m x 100 m windows with the most suitable mudflat, at least 1 km apart,
3 per site. Seeds: a 3 m grid (Lee et al. 2026 used 3 m) on the suitable pixels.
Base: the nearest dry land (flooded in under 5% of images) to the block, where a team stands.
Wind: the June to September monsoon blows from the south-west, so wind toward the north-east.

    python process_sites.py            -> real_blocks.csv, real_results.csv, fig_real_blocks.png
"""
import json
import os

import numpy as np

import experiments as E
import planner_best as PB
import planner_v2 as P2
import planner_v3 as P3
import seeding_sim as S

IMG = "site_images"
SITE_NAME = {"chakaria": "Chakaria", "nijhum_dwip": "Nijhum Dwip"}
FLOOD_LO, FLOOD_HI = 0.10, 0.50   # upper half of the tidal frame (above mean sea level)
WIN = 10                 # pixels (100 m)
MIN_SUIT = {"chakaria": 0.3, "nijhum_dwip": 0.4}   # share of suitable pixels in a block
SEP = {"chakaria": 600.0, "nijhum_dwip": 1000.0}    # m between blocks (Chakaria's chars are small)
N_BLOCKS = {"chakaria": 2, "nijhum_dwip": 3}   # Chakaria: only its main char is open mudflat
SPACING = 3.0            # m
WIND_TO = np.radians(45)  # wind blowing toward the north-east (south-west monsoon)
BAND = (0.20, 0.40)      # "precision" layout: only spots in the best height band of the flats
FLOOD_MAP = None         # set per site in main()


def refl(a):
    a = a.astype(float)
    return np.where(a > 0, a / 10000.0, np.nan)   # these COGs carry no -0.1 offset (checked: veg green ~0.04)


def nd(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def load(site):
    lo = np.load(os.path.join(IMG, f"{site}_low_tide.npz"))
    hi = np.load(os.path.join(IMG, f"{site}_high_tide.npz"))
    fr = np.load(os.path.join(IMG, f"{site}_inundation.npz"))
    return lo, hi, fr


def masks(lo, hi, fr):
    """Intertidal zone and microsite height come from the flooding frequency over all clear
    images (robust to one hazy image); the two single images are used only to find existing
    vegetation (NDVI > 0.3 in either, ignoring cloud and shadow)."""
    from scipy import ndimage
    bad = [0, 1, 3, 8, 9, 10]
    ndvi = np.full(lo["B03"].shape, -1.0)
    for im in (lo, hi):
        ok = ~np.isin(im["SCL"], bad)
        v = nd(refl(im["B08"]), refl(im["B04"]))
        ndvi = np.where(ok & (v > ndvi), v, ndvi)
    veg = ndvi > 0.3
    nodata = fr["valid"] < 15
    with np.errstate(invalid="ignore", divide="ignore"):
        flood = fr["water"] / np.maximum(fr["valid"], 1)
    water_lo = flood > 0.95                     # wet in nearly every image: channel or sea
    inter = (flood >= 0.05) & (flood <= 0.95) & ~veg & ~nodata
    suit = inter & (flood >= FLOOD_LO) & (flood <= FLOOD_HI)
    suit = ndimage.binary_opening(suit, np.ones((2, 2)))
    land = ~nodata & (flood < 0.02)
    return dict(ndvi=ndvi, water_lo=water_lo, veg=veg & ~nodata, flood=flood, inter=inter,
                suit=suit, land=land, nodata=nodata)


# Chakaria: hand-traced outline of the active channel belt at the Moheshkhali channel mouth
# (main channel, its chars and their mudflat fringes), in pixel (column, row) of the 10 m grid
# of chakaria_low_tide.npz. Everything east of it is shrimp ponds and salt pans, which fill and
# drain by hand and would otherwise look like tidal mudflat.
CHAKARIA_BELT = [(850, 1650), (1010, 1650), (1010, 1900), (1050, 2100), (1100, 2230),
                 (1000, 2300), (960, 2446), (880, 2446), (880, 2100), (840, 1800)]


def estuary_roi(flood, site, px=10.0):
    """Chakaria: inside the hand-traced channel belt. Nijhum Dwip: its flats face the open
    estuary with no ponds, so keep everything within 1 km of the large open water."""
    from scipy import ndimage
    if site == "chakaria":
        from matplotlib.path import Path
        rr, cc = np.mgrid[0:flood.shape[0], 0:flood.shape[1]]
        inside = Path(CHAKARIA_BELT).contains_points(np.c_[cc.ravel(), rr.ravel()])
        return inside.reshape(flood.shape)
    perm = flood > 0.9
    lab, n = ndimage.label(perm)
    sizes = ndimage.sum(perm, lab, range(1, n + 1))
    big = np.isin(lab, 1 + np.flatnonzero(sizes * px * px > 2e6))      # > 2 km^2 of water
    return ndimage.distance_transform_edt(~big) * px <= 1000


def choose_blocks(suit, land, site, px=10.0):
    from scipy import ndimage
    s = ndimage.uniform_filter(suit.astype(float), WIN, mode="constant")
    # need dry land within 1 km to stand on
    dist_land = ndimage.distance_transform_edt(~land) * px
    s[dist_land > 1000] = 0
    order = np.argsort(s, axis=None)[::-1]
    picked = []
    for k in order:
        i, j = np.unravel_index(k, s.shape)
        if s[i, j] < MIN_SUIT[site]:
            break
        if all(np.hypot(i - a, j - b) * px >= SEP[site] for a, b in picked):
            picked.append((i, j))
        if len(picked) == N_BLOCKS[site]:
            break
    return picked


def block_points(suit, land, center, tr):
    """3 m grid points on suitable pixels of the 100 m block; nearest dry land as base.
    Returns points and base in metres (UTM), with the base at the origin."""
    from scipy import ndimage
    i0, j0 = center[0] - WIN // 2, center[1] - WIN // 2
    a, c, e, f = tr[0], tr[2], tr[4], tr[5]          # x = c + a*col, y = f + e*row
    xs = c + a * (j0 + np.arange(0, WIN * a, SPACING) / a)
    ys = f + e * (i0 + np.arange(0, WIN * abs(e), SPACING) / abs(e))
    X, Y = np.meshgrid(xs + SPACING / 2, ys - SPACING / 2)
    col = np.floor((X - c) / a).astype(int)
    row = np.floor((Y - f) / e).astype(int)
    ok = suit[np.clip(row, 0, suit.shape[0] - 1), np.clip(col, 0, suit.shape[1] - 1)]
    pts = np.stack([X[ok], Y[ok]], axis=1)
    fpix = ((pts[:, 1] - f) / e - 0.5, (pts[:, 0] - c) / a - 0.5)     # fractional row, col
    flood_pt = ndimage.map_coordinates(FLOOD_MAP, fpix, order=1, mode="nearest")
    # base: nearest dry-land pixel centre to the block centre
    _, idx = ndimage.distance_transform_edt(~land, return_indices=True)
    bi, bj = idx[0][center], idx[1][center]
    base = np.array([c + a * (bj + 0.5), f + e * (bi + 0.5)])
    return pts - base, base, flood_pt


def offsets_wind(u10, cfg):
    D = P2.D
    hs = np.arange(D) * 2 * np.pi / D
    c = dict(cfg, ball_density=E.PAY["density"])
    off = S.fall_offsets(P3.H, P2.V, hs, np.full(D, WIND_TO), u10, np.zeros((D, 2)),
                         mass=E.PAY["mass"], cfg=c)
    return hs, off


def serpentine(sites):
    """Lawnmower order along the grid rows (what a pilot would program by hand)."""
    rows = np.round(sites[:, 1] / SPACING).astype(int)
    order = []
    for k, rr in enumerate(np.unique(rows)):
        idx = np.flatnonzero(rows == rr)
        idx = idx[np.argsort(sites[idx, 0])]
        order += list(idx if k % 2 == 0 else idx[::-1])
    return order


def run_block(sites, site_key, cap, rng):
    u10 = E.SITES[SITE_NAME[site_key]]
    cfg = E.base_cfg(capacity=cap)
    hs, off = offsets_wind(u10, cfg)
    out = {}
    # FLY-NN: nearest-neighbour sorties, fly to each seed in turn
    groups = P2.sorties_nn(sites, cap)
    t = 0.0
    for g in groups:
        C, st, en = P2.build_costs(sites[g], hs, off, cfg)
        o = list(range(len(g)))
        t += P2.tour_time(o, P2.travel_headings(o, sites[g]), C, st, en)
    out["FLY-NN"] = (t, len(groups))
    # FLY-LAWN: serpentine rows cut into sorties, exact DP headings (a strong hand plan)
    so = serpentine(sites)
    lg = [so[k:k + cap] for k in range(0, len(so), cap)]
    t = 0.0
    for g in lg:
        C, st, en = P2.build_costs(sites[g], hs, off, cfg)
        t += P2.dp_headings(list(range(len(g))), C, st, en)[0]
    out["FLY-LAWN"] = (t, len(lg))
    t_si, g_si = E.stop_ideal(sites, cap, cfg)
    out["STOP-IDEAL"] = (t_si, len(g_si))
    out["STOP-LEE"] = (E.stop_flight(groups, sites, 12.0), len(groups))
    b = PB.best_plan(sites, cap, hs, off, cfg, rng)
    out["BEST"] = (b["flight"], len(b["groups"]))
    probs = E.hit_probs(u10, cfg, rng)
    res = {}
    for m, (fl, k) in out.items():
        res[m] = dict(flight_min=fl / 60, sorties=k,
                      on_target_per_h=E.hits_per_hour(m if m.startswith("STOP") else "BEST",
                                                      fl, k, probs, cfg["turnaround_s"])
                      * len(sites) / E.N_SITES)
    return res, b


def _block_task(args):
    site, b_i, layout, pts, seed = args
    res, _ = run_block(pts, site, 30, np.random.default_rng(seed))
    return site, b_i, layout, len(pts), res


def main(workers=2):
    """Two layouts per block, tank 30:
       grid       every 3 m grid point on suitable mudflat (a regular planting grid, as Lee et al.)
       precision  only grid points whose flooding is in BAND (the best height band), which
                  gives the irregular microsite sets precision seeding is meant for."""
    global FLOOD_MAP
    import csv
    import multiprocessing as mp
    rows, blocks_out, maps, tasks = [], [], {}, []
    for site in SITE_NAME:
        lo, hi, fr = load(site)
        mk = masks(lo, hi, fr)
        mk["roi"] = estuary_roi(mk["flood"], site)
        mk["suit"] = mk["suit"] & mk["roi"]
        FLOOD_MAP = mk["flood"]
        tr = lo["transform"]
        picked = choose_blocks(mk["suit"], mk["land"], site)
        maps[site] = (mk, picked, tr, lo, hi)
        print(f"{SITE_NAME[site]}: suitable mudflat {mk['suit'].sum() / 100:.0f} ha, "
              f"{len(picked)} blocks", flush=True)
        for b_i, cen in enumerate(picked):
            pts, base, fl = block_points(mk["suit"], mk["land"], cen, tr)
            prec = pts[(fl >= BAND[0]) & (fl <= BAND[1])]
            d_base = float(np.linalg.norm(pts.mean(axis=0)))
            lat_lon = utm_to_lonlat(base, str(lo["crs"]))
            blocks_out.append(dict(site=SITE_NAME[site], block=b_i + 1, seeds_grid=len(pts),
                                   seeds_precision=len(prec), base_lon=round(lat_lon[0], 5),
                                   base_lat=round(lat_lon[1], 5), base_to_block_m=round(d_base, 1),
                                   mean_flooding=round(float(fl.mean()), 3)))
            np.save(f"real_block_{site}_{b_i + 1}_grid.npy", pts)
            np.save(f"real_block_{site}_{b_i + 1}_precision.npy", prec)
            for layout, p in (("grid", pts), ("precision", prec)):
                if len(p) >= 30:
                    tasks.append((site, b_i, layout, p, 100 * b_i + len(p)))
    with mp.Pool(workers) as pool:
        for site, b_i, layout, n, res in pool.imap_unordered(_block_task, tasks):
            for m, r in res.items():
                rows.append(dict(site=SITE_NAME[site], block=b_i + 1, layout=layout, cap=30,
                                 method=m, seeds=n, flight_min=round(r["flight_min"], 2),
                                 sorties=r["sorties"], on_target_per_h=round(r["on_target_per_h"], 1)))
            print(f"   {SITE_NAME[site]} block {b_i + 1} {layout:9s} ({n} seeds): "
                  + ", ".join(f"{m} {r['on_target_per_h']:.0f}" for m, r in res.items()), flush=True)
    rows.sort(key=lambda r: (r["site"], r["block"], r["layout"], r["method"]))
    for name, data in (("real_blocks.csv", blocks_out), ("real_results.csv", rows)):
        with open(name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    fig_real()


def utm_to_lonlat(xy, crs):
    """UTM (zone from the EPSG code, northern hemisphere) to lon/lat, standard formulas."""
    zone = int(crs.split(":")[1]) - 32600
    k0, a, f = 0.9996, 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x, y = xy[0] - 500000.0, xy[1]
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    p = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
         + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
         + (151 * e1 ** 3 / 96) * np.sin(6 * mu))
    n1 = a / np.sqrt(1 - e2 * np.sin(p) ** 2)
    t1 = np.tan(p) ** 2
    c1 = ep2 * np.cos(p) ** 2
    r1 = a * (1 - e2) / (1 - e2 * np.sin(p) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = p - (n1 * np.tan(p) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2)
                                       * d ** 4 / 24)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6) / np.cos(p)
    return float(np.degrees(lon) + (zone - 1) * 6 - 180 + 3), float(np.degrees(lat))


def fig_maps(maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 6))
    axes = np.atleast_1d(axes)
    for ax, (site, (mk, picked, tr)) in zip(axes, maps.items()):
        cls = np.zeros(mk["suit"].shape, int)
        cls[mk["water_lo"]] = 1
        cls[mk["inter"]] = 2
        cls[mk["veg"]] = 3
        cls[mk["suit"]] = 4
        cls[mk["nodata"]] = 0
        cmap = ListedColormap(["#ffffff", "#9ecae1", "#e6d3a3", "#74c476", "#d94801"])
        ax.imshow(cls, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        for k, (i, j) in enumerate(picked):
            ax.add_patch(plt.Rectangle((j - WIN / 2, i - WIN / 2), WIN, WIN, fill=False,
                                       lw=1.5, ec="#191919"))
            ax.text(j + WIN, i, str(k + 1), fontsize=9, color="#191919", va="center")
        ax.set_title(SITE_NAME[site], fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ["#9ecae1", "#e6d3a3", "#74c476", "#d94801"]]
    fig.legend(handles, ["water at low tide", "intertidal mudflat", "vegetation (mangrove)",
                         "suitable for seeding"], loc="lower center", ncol=4, frameon=False,
               fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("fig_real_blocks.png", dpi=200)


if __name__ == "__main__":
    main()


def fig_real():
    """Overview of each site (false colour: vegetation red) with the suitable mudflat outlined,
    and a close-up of every block with its grid and precision seed spots."""
    global FLOOD_MAP
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for r, site in enumerate(SITE_NAME):
        lo, hi, fr = load(site)
        mk = masks(lo, hi, fr)
        mk["suit"] &= estuary_roi(mk["flood"], site)
        FLOOD_MAP = mk["flood"]
        tr = lo["transform"]
        picked = choose_blocks(mk["suit"], mk["land"], site)
        rg = np.dstack([lo["B08"], lo["B04"], lo["B03"]]).astype(float)
        rh = np.dstack([hi["B08"], hi["B04"], hi["B03"]]).astype(float)
        img = np.where(lo["B03"][..., None] > 0, rg, rh)
        img = np.clip(img / np.nanpercentile(img, 98), 0, 1)
        if site == "chakaria":
            r0, r1, c0, c1 = 1550, 2446, 760, 1200
        else:
            r0, r1, c0, c1 = 200, 1200, 400, 1780
        ax = axes[r, 0]
        ax.imshow(img[r0:r1, c0:c1], extent=(c0, c1, r1, r0))
        ax.contour(np.arange(c0, c1), np.arange(r0, r1), mk["suit"][r0:r1, c0:c1], [0.5],
                   colors="#ffd400", linewidths=0.6)
        if site == "chakaria":
            xs, ys = zip(*(CHAKARIA_BELT + [CHAKARIA_BELT[0]]))
            ax.plot(xs, ys, color="white", ls="--", lw=0.8)
        for k, (i, j) in enumerate(picked):
            ax.add_patch(plt.Rectangle((j - 5, i - 5), 10, 10, fill=False, ec="cyan", lw=1.5))
            ax.text(j + 9, i, str(k + 1), color="white", fontsize=8, va="center")
        km = 1000 / 10
        ax.plot([c0 + 15, c0 + 15 + km], [r1 - 20, r1 - 20], color="white", lw=2)
        ax.text(c0 + 15 + km / 2, r1 - 30, "1 km", color="white", fontsize=7, ha="center")
        ax.set_title(f"{SITE_NAME[site]}: suitable mudflat (yellow) and blocks", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for k in range(len(picked), 3):
            axes[r, k + 1].axis("off")
        for k, cen in enumerate(picked[:3]):
            ax = axes[r, k + 1]
            pts, base, fl = block_points(mk["suit"], mk["land"], cen, tr)
            i, j = cen
            sl = (slice(i - 15, i + 15), slice(j - 15, j + 15))
            a_, c_, e_, f_ = tr[0], tr[2], tr[4], tr[5]
            ext = (c_ + a_ * (j - 15) - base[0], c_ + a_ * (j + 15) - base[0],
                   f_ + e_ * (i + 15) - base[1], f_ + e_ * (i - 15) - base[1])
            ax.imshow(img[sl], extent=ext)
            prec = (fl >= BAND[0]) & (fl <= BAND[1])
            ax.scatter(pts[~prec, 0], pts[~prec, 1], s=1.2, color="#d9d9d9", lw=0)
            ax.scatter(pts[prec, 0], pts[prec, 1], s=1.6, color="#ff7f0e", lw=0)
            ax.set_title(f"block {k + 1}: {len(pts)} grid spots, {prec.sum()} precision",
                         fontsize=8)
            ax.tick_params(labelsize=6)
            ax.set_xlabel("m east of take-off point", fontsize=7)
    fig.tight_layout()
    fig.savefig("fig_real_blocks.png", dpi=200)


def fig_real_results():
    """Seeds on target per hour relative to ideal stop-and-drop, per real block and layout."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open("real_results.csv")))
    blocks = list(dict.fromkeys((r["site"], r["block"]) for r in rows))
    methods = [("BEST", "BEST", "#257de0"), ("FLY-LAWN", "lawnmower rows", "#f2a600"),
               ("FLY-NN", "FLY-NN", "#00b894"), ("STOP-LEE", "STOP-LEE (12 s)", "#666666")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, layout in zip(axes, ("grid", "precision")):
        for mi, (m, lab, col) in enumerate(methods):
            xs, ys = [], []
            for bi, (s, b) in enumerate(blocks):
                get = {r["method"]: float(r["on_target_per_h"]) for r in rows
                       if r["site"] == s and r["block"] == b and r["layout"] == layout}
                if m in get:
                    xs.append(bi + (mi - 1.5) * 0.12)
                    ys.append(get[m] / get["STOP-IDEAL"])
            ax.scatter(xs, ys, s=36, color=col, edgecolor="white", lw=1, label=lab, zorder=3)
        ax.axhline(1.0, color="#666666", ls="--", lw=1)
        ax.text(-0.45, 1.02, "ideal stop-and-drop = 1", fontsize=7, color="#666666")
        n = {(r["site"], r["block"]): r["seeds"] for r in rows if r["layout"] == layout}
        ax.set_xticks(range(len(blocks)), [f"{s.split()[0]} {b}\n{n[(s, b)]} seeds" for s, b in blocks],
                      fontsize=7)
        ax.set_title({"grid": "Regular 3 m grid on suitable mudflat",
                      "precision": "Precision spots (best height band only)"}[layout], fontsize=9)
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("seeds on target per hour\n(relative to ideal stop-and-drop)", fontsize=8)
    axes[1].legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig("fig_real_results.png", dpi=200)
