"""
Planner v3: tide windows, two Bangladesh sites, Lee et al. (JFR 2026) baselines.

New in v3
---------
1. Tide windows (large field of 2,000 microsites on a 3 m grid, one drone, one tide cycle).
   A microsite can only be seeded while its mudflat is exposed, and at
   least TAU_ANCHOR before the water returns (a floating propagule would wash away).
   Simple semidiurnal tide h(t) = A cos(2 pi t / 12.42 h), t = 0 at high water.
   Tide ranges from TPXO10-atlas v2 (tides_tpxo.py, tide_tpxo_summary.csv): mean daily range
       Chakaria 2.58 m, Nijhum Dwip 2.14 m; spring and neap about 1.5x and 0.52x the mean.
   Mean, spring (x1.4) and neap (x0.6) tides.
2. Real wind from ERA5 (fetch_wind.py, July mean at 10 m): Chakaria 5.2, Nijhum Dwip 7.4 m/s.
3. Calibration to Lee et al. (JFR 2026, doi 10.1002/rob.70344):
       GNSS position std 0.27 m per axis   (their 95% coverage radius 0.66 m at 5 m)
       servo release latency 0.3 s (compensated, so it shifts the release point only)
4. Baselines
       STOP-LEE    stop and drop, 12 s fixed cost per seed (their mission: 390 s / 27 seeds
                   = 14.4 s per seed including travel; travel modelled separately)
       STOP-IDEAL  stop and drop with an ideal autopilot: decel/accel + 1.5 s settle + 0.3 s servo
       FLY-NN      drop while flying, no route planning (Lee et al.'s proposed future work)
       OURS-BLIND  our ALNS planner ignoring tides (ablation)
       OURS        our ALNS planner with tide windows and heading choice
   Every baseline gets the better of two visiting orders: nearest neighbour or
   earliest deadline first.
5. Lee replica: their 27-waypoint, 3 m grid mission without tides, for a direct
   per-seed time comparison with their measured 14.4 s and their 2 s target.

Run:  python planner_v3.py      (needs planner_v2.py and seeding_sim.py in the same folder)
"""

import csv
import time
import numpy as np
import seeding_sim as S
import planner_v2 as P2

D, V, H, L = P2.D, P2.V, P2.H, P2.L_APPROACH
CFG = dict(P2.CFG)
CFG.update(pos_std=0.27, release_latency=0.3)

SITES = {
    "Chakaria":    dict(u10=5.2, tide_range=2.58),   # TPXO10-atlas v2 mean daily range
    "Nijhum Dwip": dict(u10=7.4, tide_range=2.14),
}
TIDES = {"mean": 1.0, "spring": 1.5, "neap": 0.52}   # TPXO: spring 3.87/2.58, neap 1.33/2.58
T_TIDE = 12.42 * 3600
TAU_ANCHOR = 3600.0           # s that a dropped propagule must stay dry (assumption, sweep later)
AVICENNIA = dict(mass=0.00328, density=940.0)
SEED_BALL = dict(mass=0.0175, density=1200.0)
N_SITES, FIELD = 300, 150.0
CAPACITIES = [30, 100]
V_STOP = 5.0                  # m/s cruise for stop-and-drop (PX4 default)
T_STOP = {"STOP-LEE": 12.0,
          "STOP-IDEAL": None}       # None: minimum-time rest-to-rest legs + hover hold (pmm)
ALNS_ITERS = 1200
INF = np.inf


# ------------------------------------------------------------------ geometry and costs
def offsets(u10, pay, cfg):
    hs = np.arange(D) * 2 * np.pi / D
    c = dict(cfg, ball_density=pay["density"])
    off = S.fall_offsets(H, V, hs, np.zeros(D), u10, np.zeros((D, 2)),
                         mass=pay["mass"], cfg=c)
    return hs, off


def build_costs(targets, hs, off, cfg):
    """Chunked version of planner_v2.build_costs (uses far less memory)."""
    U = P2.unit(hs)
    R = targets[:, None, :] - off[None]
    A = R - L * U[None]
    n = len(targets)
    C = np.empty((n, n, D, D), dtype=np.float32)
    for i in range(n):
        C[i] = P2.pair_costs(R, A, U, i, cfg)
    st, en = P2.start_end_costs(R, A, U, cfg)
    return C, st.astype(np.float32), en.astype(np.float32)


# ------------------------------------------------------------------ tides
def make_field(rng, tide_range):
    xy = rng.uniform(5, FIELD, (N_SITES, 2))
    a_mean = tide_range / 2
    # landward (x = 0) high ground, seaward (x = FIELD) low ground
    z = a_mean * (0.6 - 1.0 * xy[:, 0] / FIELD) + rng.normal(0, 0.05 * a_mean, N_SITES)
    return xy, z


def windows(z, amp):
    """Seeding window [a, b] per site within one tide cycle (t = 0 at high water)."""
    a = np.zeros_like(z)
    b = np.full_like(z, T_TIDE)
    inside = np.abs(z) < amp
    t1 = T_TIDE / (2 * np.pi) * np.arccos(np.clip(z / amp, -1, 1))
    a[inside] = t1[inside]
    b[inside] = (T_TIDE - t1[inside]) - TAU_ANCHOR
    never = z <= -amp
    a[never], b[never] = INF, -INF
    return a, b


# ------------------------------------------------------------------ evaluators
def eval_fly(seq, C, st, en, wa, wb, cap, heads=None, want_times=False):
    """Simulate sorties of `cap` sites in sequence order; skip sites whose window is missed."""
    missed, over, flight_total, ready, finish = 0, 0, 0.0, 0.0, 0.0
    times = np.zeros(len(seq))
    for c0 in range(0, len(seq), cap):
        chunk = seq[c0:c0 + cap]
        first = chunk[0]
        start = max(ready, wa[first] - float(st[first].min())) if np.isfinite(wa[first]) else ready
        at_base, t_base, cur, f = True, start, None, None
        for k, j in enumerate(chunk):
            cand = (t_base + st[j]) if at_base else (f[:, None] + C[cur, j]).min(axis=0)
            cand = np.maximum(cand, wa[j])
            cand[cand > wb[j]] = INF
            if heads is not None:
                keep = cand[heads[c0 + k]]
                cand = np.full(D, INF)
                cand[heads[c0 + k]] = keep
            if not np.isfinite(cand).any():
                missed += 1
                times[c0 + k] = (t_base if at_base else float(f.min()))
                continue
            at_base, cur, f = False, j, cand
            times[c0 + k] = float(f.min())
        end = t_base if at_base else float((f + en[cur]).min())
        fl = end - start
        flight_total += fl
        over += int(fl > CFG["battery_s"])
        if not at_base:
            ready = end + CFG["turnaround_s"]
            finish = end
    obj = missed * 1e6 + over * 1e5 + finish
    out = dict(missed=missed, over=over, finish=finish, flight=flight_total, obj=obj)
    if want_times:
        out["times"] = times
    return out


def eval_stop(seq, xy, wa, wb, cap, t_stop):
    missed, over, flight_total, ready, finish = 0, 0, 0.0, 0.0, 0.0
    base = np.zeros(2)
    if t_stop is None:                      # STOP-IDEAL: exact rest-to-rest legs + hold
        cst = P2.pmm_cost(CFG)
        leg = lambda a, b: float(cst.rest_to_rest(np.linalg.norm(a - b)))
        t_stop = CFG["hover_settle"] + 0.3
    else:                                   # STOP-LEE: cruise legs + measured stop cost
        leg = lambda a, b: float(np.linalg.norm(a - b)) / V_STOP
    for c0 in range(0, len(seq), cap):
        chunk = seq[c0:c0 + cap]
        first = chunk[0]
        lead = leg(xy[first], base)
        start = max(ready, wa[first] - lead) if np.isfinite(wa[first]) else ready
        t, pos, flew = start, base, False
        for j in chunk:
            arr = max(t + leg(xy[j], pos), wa[j])
            drop = arr + t_stop
            if drop > wb[j]:
                missed += 1
                continue
            t, pos, flew = drop, xy[j], True
        end = t + leg(pos, base)
        fl = end - start
        flight_total += fl
        over += int(fl > CFG["battery_s"])
        if flew:
            ready = end + CFG["turnaround_s"]
            finish = end
    return dict(missed=missed, over=over, finish=finish, flight=flight_total)


# ------------------------------------------------------------------ orders
def order_nn(xy, idx):
    rem, pos, out = list(idx), np.zeros(2), []
    while rem:
        d = np.linalg.norm(xy[rem] - pos, axis=1)
        out.append(rem.pop(int(np.argmin(d))))
        pos = xy[out[-1]]
    return out


def order_edf(xy, idx, wb, block=10):
    """Earliest deadline first, nearest neighbour inside small blocks of deadlines."""
    by_b = sorted(idx, key=lambda i: wb[i])
    out = []
    for k in range(0, len(by_b), block):
        out += order_nn(xy, by_b[k:k + block]) if not out else \
            _nn_from(xy, by_b[k:k + block], xy[out[-1]])
    return out


def _nn_from(xy, idx, pos):
    rem, out = list(idx), []
    while rem:
        d = np.linalg.norm(xy[rem] - pos, axis=1)
        out.append(rem.pop(int(np.argmin(d))))
        pos = xy[out[-1]]
    return out


def travel_heads(seq, xy):
    prev, out = np.zeros(2), []
    for i in seq:
        d = xy[i] - prev
        out.append(int(round((np.arctan2(d[1], d[0]) % (2 * np.pi)) / (2 * np.pi / D))) % D)
        prev = xy[i]
    return out


# ------------------------------------------------------------------ ALNS with tide windows
def alns_tide(seq0, xy, C, st, en, wa, wb, cap, rng, iters=ALNS_ITERS):
    Cmin = C.min(axis=(2, 3))
    stmin, enmin = st.min(axis=1), en.min(axis=1)
    mid = np.where(np.isfinite(wa), (wa + np.minimum(wb, T_TIDE)) / 2, 0)
    cur = list(seq0)
    ev = eval_fly(cur, C, st, en, wa, wb, cap, want_times=True)
    best, best_ev = list(cur), ev
    n = len(cur)
    temp0 = 0.005 * ev["finish"] + 1.0
    for it in range(iters):
        temp = temp0 * (1 - it / iters) + 1e-6
        k = int(rng.integers(3, 13))
        op = rng.integers(4)
        if op == 0:
            rem = list(rng.choice(cur, k, replace=False))
        elif op == 1:                                   # spatially related
            s0 = cur[int(rng.integers(n))]
            d = np.linalg.norm(xy[cur] - xy[s0], axis=1)
            rem = [cur[p] for p in np.argsort(d)[:k]]
        elif op == 2:                                   # similar tide window
            s0 = cur[int(rng.integers(n))]
            d = np.abs(mid[cur] - mid[s0])
            rem = [cur[p] for p in np.argsort(d)[:k]]
        else:                                           # a contiguous segment
            p0 = int(rng.integers(0, n - k))
            rem = cur[p0:p0 + k]
        rem_set = set(rem)
        part = [s for s in cur if s not in rem_set]
        tpos = ev["times"]
        tmap = {s: t for s, t in zip(cur, tpos)}
        for s in rng.permutation(rem):
            s = int(s)
            m = len(part)
            prev = np.array([-1] + part)
            nxt = np.array(part + [-1])
            a_cost = np.where(prev < 0, stmin[s], Cmin[np.maximum(prev, 0), s])
            b_cost = np.where(nxt < 0, enmin[s], Cmin[s, np.maximum(nxt, 0)])
            ab = np.where((prev < 0) | (nxt < 0),
                          np.where(prev < 0, stmin[np.maximum(nxt, 0)], enmin[np.maximum(prev, 0)]),
                          Cmin[np.maximum(prev, 0), np.maximum(nxt, 0)])
            ab = np.where((prev < 0) & (nxt < 0), 0, ab)
            delta = a_cost + b_cost - ab
            t_est = np.array([tmap.get(int(p), 0.0) if p >= 0 else 0.0 for p in prev])
            pen = 0.5 * (np.maximum(0, wa[s] - t_est) + np.maximum(0, t_est - wb[s]))
            pos = int(np.argmin(delta + pen + rng.random(m + 1) * 2.0))
            part.insert(pos, s)
            tmap[s] = t_est[pos]
        cand = eval_fly(part, C, st, en, wa, wb, cap, want_times=True)
        if cand["obj"] < ev["obj"] or rng.random() < np.exp((ev["obj"] - cand["obj"]) / temp):
            cur, ev = part, cand
            if cand["obj"] < best_ev["obj"]:
                best, best_ev = list(part), cand
    return best, best_ev


# ------------------------------------------------------------------ experiments
def tide_experiment(rng):
    """Large field (2,000 microsites), one drone, one tide cycle.

    Hierarchical plan (scales to thousands of sites):
      1. cluster sites into sorties of `cap` sites
           spatial     nearest-neighbour chunks from the base (tide-blind)
           tide-aware  elevation bands first, nearest-neighbour chunks inside each band
      2. route each sortie (stop-and-drop: nearest neighbour; FLY-NN: nearest neighbour with
         travel headings; OURS: ALNS + exact DP headings from planner_v2)
      3. schedule sorties over the tide with the same greedy earliest-deadline scheduler
         for every method. A drop counts only if it falls inside its site's window.
    Baselines get the better of the two clusterings; OURS-BLIND uses spatial clusters only.
    """
    rows = []
    for site, sp in SITES.items():
        xy, z = make_field_large(rng, sp["tide_range"])
        hs, off = offsets(sp["u10"], AVICENNIA, CFG)
        cfg_h = dict(CFG, ball_density=AVICENNIA["density"])
        p_fly = {k: S.hit_probability("flythrough_comp", sp["u10"], AVICENNIA["mass"],
                                      dict(cfg_h, pos_std=s), rng)[0]
                 for k, s in (("GNSS", 0.27), ("RTK", 0.05))}
        p_stop = {k: S.hit_probability("stop_drop_5m_comp", sp["u10"], AVICENNIA["mass"],
                                       dict(cfg_h, pos_std=s), rng)[0]
                  for k, s in (("GNSS", 0.27), ("RTK", 0.05))}
        for cap in CAPACITIES:
            clus = {"spatial": cluster_spatial(xy, cap), "tide": cluster_tide(xy, z, cap)}
            routes = {}                    # (method, clustering) -> list of (sites, tau, dur)
            t0 = time.time()
            for cname, groups in clus.items():
                for m in ("STOP-LEE", "STOP-IDEAL", "FLY-NN", "OURS"):
                    routes[(m, cname)] = [route_sortie(m, g, xy, hs, off, rng) for g in groups]
            print(f"{site} tank {cap}: routes in {time.time() - t0:.0f} s")
            for tide, fac in TIDES.items():
                amp = sp["tide_range"] / 2 * fac
                wa, wb = windows(z, amp)
                seedable = int(np.sum(wb >= wa))
                res = {}
                for m in ("STOP-LEE", "STOP-IDEAL", "FLY-NN"):
                    res[m] = max((schedule(routes[(m, c)], wa, wb) for c in clus),
                                 key=lambda r: r[0])
                res["OURS-BLIND"] = schedule(routes[("OURS", "spatial")], wa, wb)
                res["OURS"] = schedule(routes[("OURS", "tide")], wa, wb)
                for m, (placed, flown) in res.items():
                    p = p_stop if m.startswith("STOP") else p_fly
                    rows.append(dict(site=site, tide=tide, capacity=cap, method=m,
                                     seedable=seedable, seeded=placed, sorties=flown,
                                     hits_GNSS=round(placed * p["GNSS"], 1),
                                     hits_RTK=round(placed * p["RTK"], 1)))
                print(f"  {tide}: " + ", ".join(f"{m} {r[0]}" for m, r in res.items()) +
                      f"  (of {seedable} seedable)")
    return rows


N_LARGE = 2000


def make_field_large(rng, tide_range):
    """Jittered 3 m grid, about 134 m x 134 m; base on the landward edge at (0, 0)."""
    side = int(np.ceil(np.sqrt(N_LARGE)))
    gx, gy = np.meshgrid(np.arange(side) * 3.0, np.arange(side) * 3.0)
    xy = np.stack([gx.ravel(), gy.ravel()], 1)[:N_LARGE]
    xy = xy + rng.normal(0, 0.4, xy.shape) + np.array([5.0, -side * 1.5])
    a_mean = tide_range / 2
    z = a_mean * (0.6 - 1.0 * xy[:, 0] / xy[:, 0].max()) + rng.normal(0, 0.05 * a_mean, len(xy))
    return xy, z


def cluster_spatial(xy, cap):
    return [g for g in _chunks(order_nn(xy, list(range(len(xy)))), cap)]


def cluster_tide(xy, z, cap, sorties_per_band=4):
    by_z = list(np.argsort(z))                      # lowest (most seaward) first
    band = cap * sorties_per_band
    groups = []
    for k in range(0, len(by_z), band):
        members = [int(i) for i in by_z[k:k + band]]
        groups += list(_chunks(order_nn(xy, members), cap))
    return groups


def _chunks(seq, n):
    for k in range(0, len(seq), n):
        yield seq[k:k + n]


def route_sortie(method, g, xy, hs, off, rng):
    """Returns (sites in drop order, drop times from takeoff, sortie duration)."""
    tg = xy[g]
    if method.startswith("STOP"):
        ts = T_STOP[method]
        if ts is None:                       # STOP-IDEAL: exact rest-to-rest legs + hold
            cst = P2.pmm_cost(CFG)
            leg = lambda a, b: float(cst.rest_to_rest(np.linalg.norm(a - b)))
            ts = CFG["hover_settle"] + 0.3
        else:
            leg = lambda a, b: float(np.linalg.norm(a - b)) / V_STOP
        t, pos, tau = 0.0, np.zeros(2), []
        for p in tg:
            t += leg(p, pos) + ts
            tau.append(t)
            pos = p
        return np.array(g), np.array(tau), t + leg(pos, np.zeros(2))
    C, st, en = P2.build_costs(tg, hs, off, CFG)
    order = list(range(len(g)))
    if method == "FLY-NN":
        heads = travel_heads(order, tg)
    else:
        order, _ = P2.alns(order, tg, C, st, en, rng, iters=400 if len(g) > 50 else 800)
        _, heads = P2.dp_headings(order, C, st, en)
    t = float(st[order[0], heads[0]])
    tau = [t]
    for k in range(1, len(order)):
        t += float(C[order[k - 1], order[k], heads[k - 1], heads[k]])
        tau.append(t)
    dur = t + float(en[order[-1], heads[-1]])
    return np.array(g)[order], np.array(tau), dur


def schedule(sorties, wa, wb, step=60.0):
    """One drone, greedy: among sorties that can start now at their best, earliest deadline
    first; otherwise wait for the soonest. Returns (seeds placed, sorties flown)."""
    grid = np.arange(0.0, T_TIDE, step)
    prof = []
    for sites, tau, dur in sorties:
        drop = grid[:, None] + tau[None, :]
        prof.append(((drop >= wa[sites]) & (drop <= wb[sites])).sum(axis=1))
    remaining = [k for k in range(len(sorties)) if prof[k].max() > 0]
    t, placed, flown = 0.0, 0, 0
    while remaining:
        gi = int(np.ceil(t / step))
        if gi >= len(grid):
            break
        cand = []
        for k in remaining:
            p = prof[k][gi:]
            mx = p.max()
            if mx == 0:
                continue
            good = p >= mx
            first = gi + int(np.argmax(good))
            last = gi + len(p) - 1 - int(np.argmax(good[::-1]))
            cand.append((k, first, last))
        if not cand:
            break
        avail = [c for c in cand if c[1] <= gi]
        k, first, _ = min(avail, key=lambda c: c[2]) if avail else min(cand, key=lambda c: c[1])
        s_i = max(first, gi)
        placed += int(prof[k][s_i])
        flown += 1
        t = grid[s_i] + sorties[k][2] + CFG["turnaround_s"]
        remaining.remove(k)
    return placed, flown


def lee_replica(rng):
    """Lee et al.'s 27-waypoint mission: 9 x 3 grid, 3 m spacing, seed balls, light wind."""
    gx, gy = np.meshgrid(np.arange(9) * 3.0, np.arange(3) * 3.0)
    xy = np.stack([gx.ravel(), gy.ravel()], axis=1) + np.array([10.0, 10.0])
    hs, off = offsets(3.0, SEED_BALL, CFG)
    C, st, en = build_costs(xy, hs, off, CFG)
    idx = list(range(len(xy)))
    serp = [r * 9 + (c if r % 2 == 0 else 8 - c) for r in range(3) for c in range(9)]
    wa, wb = np.zeros(len(xy)), np.full(len(xy), INF)
    fly_nn = eval_fly(serp, C, st, en, wa, wb, 30, heads=travel_heads(serp, xy))
    _, ours = alns_tide(serp, xy, C, st, en, wa, wb, 30, rng, iters=1500)
    import experiments as E                      # STOP-IDEAL with its own planned order
    ideal = dict(flight=E.stop_ideal(xy, 30, dict(CFG))[0])
    import planner_best as PB
    best = PB.best_plan(xy, 30, hs, off, CFG, rng)["flight"]
    n = len(xy)
    return [
        dict(method="Lee et al. as flown (measured, incl. takeoff and return)", s_per_seed=round(390 / 27, 1)),
        dict(method="Lee et al. target for in-flight release (stated, not measured)", s_per_seed=2.0),
        dict(method="STOP-IDEAL (model)", s_per_seed=round(ideal["flight"] / n, 2)),
        dict(method="FLY-NN, serpentine, no planning (model)", s_per_seed=round(fly_nn["flight"] / n, 2)),
        dict(method="OURS, old ALNS planner (model)", s_per_seed=round(ours["flight"] / n, 2)),
        dict(method="BEST, final planner (model)", s_per_seed=round(best / n, 2)),
    ]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(21)
    lee = lee_replica(rng)
    print("\nLee replica (27 seeds, 3 m grid):")
    for r in lee:
        print(f"  {r['method']:<62} {r['s_per_seed']:>6} s per seed")
    with open("lee_replica_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lee[0].keys())
        w.writeheader()
        w.writerows(lee)

    rows = tide_experiment(rng)
    with open("tide_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    methods = ["STOP-LEE", "STOP-IDEAL", "FLY-NN", "OURS-BLIND", "OURS"]
    fig, axes = plt.subplots(len(SITES), len(CAPACITIES), figsize=(11, 6.5), sharey=True)
    for r_i, site in enumerate(SITES):
        for c_i, cap in enumerate(CAPACITIES):
            ax = axes[r_i, c_i]
            for t_i, tide in enumerate(TIDES):
                for m_i, m in enumerate(methods):
                    r = next(x for x in rows if x["site"] == site and x["tide"] == tide
                             and x["capacity"] == cap and x["method"] == m)
                    ax.bar(t_i + m_i * 0.16, 100 * r["seeded"] / r["seedable"], width=0.15,
                           color=f"C{m_i}", label=m if t_i == 0 else None)
            ax.set_xticks([t + 0.32 for t in range(len(TIDES))], list(TIDES))
            ax.set_title(f"{site}, tank {cap}")
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.3, axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("% of 2,000 sites seeded\nin one tide cycle")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig("tide_results.png", dpi=150)
    print("\nSaved lee_replica_results.csv, tide_results.csv, tide_results.png")


if __name__ == "__main__":
    main()
