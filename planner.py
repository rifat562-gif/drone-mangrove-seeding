"""
Heading-aware route planner for fly-through seeding (first version).

Idea (the "cluster form" from the proposal):
    Each microsite i gets D options, one per approach heading h.
    Option (i, h) has its own release point: target_i minus the predicted
    fall offset for heading h (drone speed + wind). The drone flies a short
    straight approach of length L_APPROACH along h before each release, so the
    release heading is real, not assumed.
    Travel time between options = distance / speed + turn penalties.

Three methods are compared on the same sorties:
    M0  nearest-neighbour order, heading = direction of travel (no planning)
    M1  nearest-neighbour order, best headings by dynamic programming (exact
        for a fixed order: O(N * D^2))
    M2  improved order by local search (2-opt + or-opt, simulated annealing),
        with exact DP headings at every step = the proposed planner

Reported against the best stop-and-drop method from seeding_sim.py.

Run:  python3 planner.py
"""

import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seeding_sim as S

D = 12                 # headings
L_APPROACH = 3.0       # m straight approach before release
WIND = 6.0             # m/s at 10 m, along +x
MASS = 0.0175          # kg
FLY = S.STRATEGIES["flythrough_comp"]
LS_ITERS = 4000        # local-search moves per sortie
TURN_FACTORS = [1.0, 2.0, 3.0]
CAPACITIES = [30, 100]


def unit(h):
    return np.stack([np.cos(h), np.sin(h)], axis=-1)


def turn_time(u1, u2, cfg):
    """Time lost turning from direction u1 to u2 (same model as seeding_sim)."""
    cosang = np.clip(np.sum(u1 * u2, axis=-1), -1, 1)
    return cfg["turn_factor"] * (1 - cosang) / 2 * 2 * FLY["cruise"] / cfg["accel"]


def heading_offsets(cfg):
    """Predicted landing offset for each heading, using the mean wind (no gust)."""
    hs = np.arange(D) * 2 * np.pi / D
    off = S.fall_offsets(FLY["h"], FLY["v_rel"], hs, np.zeros(D), WIND,
                         np.zeros((D, 2)), mass=MASS, cfg=cfg)
    return hs, off


def build_costs(targets, cfg, hs, off):
    """Cost tensor C[a, b, h, h2] for option (a,h) -> (b,h2), plus base legs."""
    v = FLY["cruise"]
    U = unit(hs)                                         # (D,2)
    R = targets[:, None, :] - off[None, :, :]            # release points (N,D,2)
    A = R - L_APPROACH * U[None, :, :]                   # approach starts (N,D,2)

    leg = A[None, :, None, :, :] - R[:, None, :, None, :]   # (N,N,D,D,2)
    dist = np.linalg.norm(leg, axis=-1)
    dirn = leg / np.maximum(dist[..., None], 1e-9)
    t1 = turn_time(U[None, None, :, None, :], dirn, cfg)
    t2 = turn_time(dirn, U[None, None, None, :, :], cfg)
    C = (dist + L_APPROACH) / v + t1 + t2

    base = np.zeros(2)
    leg0 = A - base                                      # base -> approach start
    d0 = np.linalg.norm(leg0, axis=-1)
    start = (d0 + L_APPROACH) / v + turn_time(leg0 / np.maximum(d0[..., None], 1e-9),
                                              U[None], cfg)
    leg1 = base - R
    d1 = np.linalg.norm(leg1, axis=-1)
    end = d1 / v + turn_time(U[None], leg1 / np.maximum(d1[..., None], 1e-9), cfg)
    return C, start, end


def dp_headings(order, C, start, end):
    """Exact best headings for a fixed visiting order. Returns (time, headings)."""
    f = start[order[0]].copy()
    back = []
    for a, b in zip(order[:-1], order[1:]):
        M = f[:, None] + C[a, b]
        back.append(np.argmin(M, axis=0))
        f = M.min(axis=0)
    f = f + end[order[-1]]
    h = int(np.argmin(f))
    total = float(f[h])
    hs = [h]
    for bp in reversed(back):
        h = int(bp[h])
        hs.append(h)
    return total, hs[::-1]


def fixed_headings_time(order, headings, C, start, end):
    t = start[order[0], headings[0]]
    for k in range(1, len(order)):
        t += C[order[k - 1], order[k], headings[k - 1], headings[k]]
    return float(t + end[order[-1], headings[-1]])


def travel_headings(order, targets):
    """M0: heading = direction from the previous target (base for the first)."""
    prev = np.zeros(2)
    out = []
    for i in order:
        d = targets[i] - prev
        ang = np.arctan2(d[1], d[0]) % (2 * np.pi)
        out.append(int(round(ang / (2 * np.pi / D))) % D)
        prev = targets[i]
    return out


def local_search(order, C, start, end, rng, iters=LS_ITERS):
    """2-opt and or-opt moves, simulated annealing, exact DP headings each step."""
    cur = list(order)
    cur_t, _ = dp_headings(cur, C, start, end)
    best, best_t = list(cur), cur_t
    n = len(cur)
    if n < 4:
        return best, best_t
    temp0 = 0.02 * cur_t / n
    for it in range(iters):
        temp = temp0 * (1 - it / iters) + 1e-9
        cand = list(cur)
        if rng.random() < 0.5:                       # 2-opt: reverse a segment
            i, j = sorted(rng.choice(n, 2, replace=False))
            cand[i:j + 1] = cand[i:j + 1][::-1]
        else:                                        # or-opt: move 1-3 sites
            k = int(rng.integers(1, 4))
            i = int(rng.integers(0, n - k + 1))
            seg = cand[i:i + k]
            del cand[i:i + k]
            j = int(rng.integers(0, len(cand) + 1))
            cand[j:j] = seg
        t, _ = dp_headings(cand, C, start, end)
        if t < cur_t or rng.random() < np.exp((cur_t - t) / temp):
            cur, cur_t = cand, t
            if t < best_t:
                best, best_t = list(cand), t
    return best, best_t


def sorties_nn(sites, capacity):
    """Same sortie split for every method: greedy nearest neighbour from the base."""
    remaining = list(range(len(sites)))
    out = []
    while remaining:
        pos, tour = np.zeros(2), []
        while remaining and len(tour) < capacity:
            d = np.linalg.norm(sites[remaining] - pos, axis=1)
            j = int(np.argmin(d))
            tour.append(remaining.pop(j))
            pos = sites[tour[-1]]
        out.append(tour)
    return out


def main():
    base_cfg = dict(S.CONFIG)
    base_cfg["n_drops"] = 3000
    rng = np.random.default_rng(3)
    sites = rng.uniform(5, base_cfg["field_m"], (base_cfg["n_sites"], 2))
    hs, off = heading_offsets(base_cfg)

    rows = []
    example = None
    for tf in TURN_FACTORS:
        for cap in CAPACITIES:
            cfg = dict(base_cfg, turn_factor=tf, capacity=cap)
            p_fly, _ = S.hit_probability("flythrough_comp", WIND, MASS, cfg, rng)
            stop = []
            for name in ("stop_drop_5m", "stop_drop_5m_comp"):
                p, _ = S.hit_probability(name, WIND, MASS, cfg, rng)
                t, n, _ = S.nearest_neighbor_sorties(sites, cfg, S.STRATEGIES[name])
                stop.append(p * n / (t / 3600))
            best_stop = max(stop)

            flight = {"M0": 0.0, "M1": 0.0, "M2": 0.0}
            over_battery = 0
            t0 = time.time()
            groups = sorties_nn(sites, cap)
            for g in groups:
                tg = sites[g]
                C, st, en = build_costs(tg, cfg, hs, off)
                order = list(range(len(g)))                       # NN order already
                m0 = fixed_headings_time(order, travel_headings(order, tg), C, st, en)
                m1, _ = dp_headings(order, C, st, en)
                o2, m2 = local_search(order, C, st, en, rng)
                flight["M0"] += m0
                flight["M1"] += m1
                flight["M2"] += m2
                over_battery += int(m2 > cfg["battery_s"])
                if example is None and cap == 100 and tf == 2.0:
                    _, h0 = None, travel_headings(order, tg)
                    _, h2 = dp_headings(o2, C, st, en)
                    example = (tg, order, h0, o2, h2, off)
            runtime = time.time() - t0
            turnaround = len(groups) * cfg["turnaround_s"]
            for m in ("M0", "M1", "M2"):
                mission = flight[m] + turnaround
                hph = p_fly * len(sites) / (mission / 3600)
                rows.append(dict(turn_factor=tf, capacity=cap, method=m,
                                 flight_min=round(flight[m] / 60, 1),
                                 hits_per_h=round(hph, 1),
                                 best_stop_per_h=round(best_stop, 1),
                                 speedup_vs_stop=round(hph / best_stop, 2),
                                 planner_s=round(runtime, 1) if m == "M2" else "",
                                 sorties_over_battery=over_battery if m == "M2" else ""))

    with open("planner_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"{'turn x':>6} {'tank':>5} {'method':>6} {'flight min':>10} {'hits/h':>7} "
          f"{'stop/h':>7} {'vs stop':>7}")
    for r in rows:
        print(f"{r['turn_factor']:>6} {r['capacity']:>5} {r['method']:>6} "
              f"{r['flight_min']:>10} {r['hits_per_h']:>7} {r['best_stop_per_h']:>7} "
              f"{r['speedup_vs_stop']:>7}")

    # figure 1: speed-up vs stop-and-drop
    fig, axes = plt.subplots(1, len(CAPACITIES), figsize=(10, 3.6), sharey=True)
    labels = {"M0": "M0 no planning", "M1": "M1 best headings",
              "M2": "M2 full planner"}
    for ax, cap in zip(axes, CAPACITIES):
        for m in ("M0", "M1", "M2"):
            ys = [r["speedup_vs_stop"] for r in rows
                  if r["capacity"] == cap and r["method"] == m]
            ax.plot(TURN_FACTORS, ys, marker="o", label=labels[m])
        ax.axhline(1.0, color="grey", ls="--", lw=1)
        ax.set_title(f"tank {cap} seed balls")
        ax.set_xlabel("turn cost (x default)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("hits/hour vs best stop-and-drop")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("planner_speedup.png", dpi=150)

    # figure 2: one sortie, before and after planning
    tg, o0, h0, o2, h2, off = example
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (order, hd, title) in zip(axes, [(o0, h0, "M0: nearest neighbour"),
                                             (o2, h2, "M2: full planner")]):
        R = np.array([tg[i] - off[h] for i, h in zip(order, hd)])
        ax.plot(np.r_[0, R[:, 0], 0], np.r_[0, R[:, 1], 0], "-", lw=0.8, color="C0")
        T = tg[order]
        for (rx, ry), (tx, ty) in zip(R, T):        # release point -> its target
            ax.plot([rx, tx], [ry, ty], color="grey", lw=0.6, ls=":")
        ax.scatter(tg[:, 0], tg[:, 1], s=12, color="C2", label="microsite")
        ax.scatter(R[:, 0], R[:, 1], s=8, color="C3", label="release point")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("One 100-site sortie, turn cost x2, wind 6 m/s from the left")
    fig.tight_layout()
    fig.savefig("planner_example_route.png", dpi=150)
    print("\nSaved planner_results.csv, planner_speedup.png, planner_example_route.png")


if __name__ == "__main__":
    main()
