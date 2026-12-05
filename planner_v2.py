"""
Planner v2: sourced parameters, corrected turn model, stronger solvers.

What changed from v1 (planner.py), following the research report:
    Turn model      2 v sin(theta/2) / a   (point-mass bang-bang bound; v1 underestimated
                    shallow turns by about 2x)
    Roughness       z0 = 0.005 m (WMO, mud flats)          v1: 0.001
    Turbulence      0.14 (EN 1991-1-4 at 5 m over mudflat)  v1: 0.20
    Release jitter  0.02 s (0.11 s actuation lag is calibrated out)   v1: 0.03
    Position error  two scenarios: RTK 0.05 m, GNSS 0.30 m per axis   v1: 0.25
    Accel / speed   3 m/s^2 and 5 m/s (PX4 defaults)
    Wind            6 m/s at 10 m (monsoon planting season, about 5.5 m/s at 5 m)
    Payloads        Avicennia marina propagule dropped bare (3.28 g, SG 0.94) and a
                    17.5 g seed ball (Lee et al.)

Solvers compared on the same sorties (pose-based generalized TSP: each site has
D heading options, each option = release point + heading):
    M0  nearest neighbour, heading = travel direction          (no planning)
    M1  nearest neighbour order + exact DP headings
    M2  simulated annealing (2-opt / or-opt) + exact DP        (v1 planner, "basic")
    M3  ALNS in the style of GLNS (random / worst / related removal, regret-free
        greedy insertion with best heading, DP re-optimisation) (proposed main solver)
    M4  GLKH baseline: Noon-Bean transformation -> asymmetric TSP -> LKH (via elkai)

Still assumptions (swept elsewhere): hover settle 1.5 s, battery swap 180 s,
seed-ball density 1200 kg/m^3.

Run:  pip install elkai     then   python3 planner_v2.py
"""

import csv
import time
import numpy as np
import elkai
import seeding_sim as S

# ---------------------------------------------------------------- parameters
CFG = dict(S.CONFIG)
CFG.update({
    "z0": 0.005,
    "turb_intensity": 0.14,
    "wind_est_std": 0.5,
    "release_jitter": 0.02,
    "accel": 3.0,
    "hover_settle": 1.5,       # assumption
    "turnaround_s": 180,       # assumption
    "battery_s": 15 * 60,
    "n_drops": 3000,
})
POS_SCENARIOS = {"RTK": 0.05, "GNSS": 0.30}
PAYLOADS = {
    "avicennia_propagule": dict(mass=0.00328, density=940.0),
    "seed_ball_17.5g": dict(mass=0.0175, density=1200.0),
}
WIND = 6.0          # m/s at 10 m
V = 5.0             # m/s fly-through speed (PX4 MPC_XY_CRUISE default)
H = 5.0             # m release height
D = 12              # heading options per site
L_APPROACH = 3.0    # m straight flight before each release
CAPACITIES = [30, 100]
SA_ITERS = 3000
ALNS_ITERS = 3000
LKH_RUNS = 3

# use these settings in the shared simulator too
S.STRATEGIES["flythrough_comp"].update(h=H, cruise=V, v_rel=V)


# ---------------------------------------------------------------- geometry
def unit(h):
    return np.stack([np.cos(h), np.sin(h)], axis=-1)


def turn_time(u1, u2, cfg=CFG):
    """Minimum extra time to turn velocity v from u1 to u2 with accel bound a."""
    cosang = np.clip(np.sum(u1 * u2, axis=-1), -1, 1)
    return cfg.get("turn_factor", 1.0) * 2 * V * np.sqrt((1 - cosang) / 2) / cfg["accel"]


def heading_offsets(cfg):
    hs = np.arange(D) * 2 * np.pi / D
    off = S.fall_offsets(H, V, hs, np.zeros(D), WIND, np.zeros((D, 2)),
                         mass=cfg["mass"], cfg=cfg)
    return hs, off


def pair_costs_old(R, A, U, i, cfg=CFG):
    """Time from option (i, h) to every option (j, h2). Shape (n, D, D).

    Normal case: fly from release point R[i,h] to the approach start A[j,h2], turning
    from heading h onto the leg and from the leg onto h2, then the straight approach.
    Fixes (v2.1):
      - a zero-length leg (A[j,h2] == R[i,h]) has no direction of its own; the drone just
        turns from h to h2 (before, it was charged two spurious 90-degree turns);
      - straight continuation: if h == h2 and R[j,h2] lies ahead of R[i,h] along h, the
        drone is already flying straight along h, so the cost is just distance / speed.
    """
    leg = A[:, None, :, :] - R[i][None, :, None, :]            # (n, h, h2, 2)
    dist = np.linalg.norm(leg, axis=-1)
    Uh2 = np.broadcast_to(U[None, None, :, :], leg.shape)
    dirn = np.where(dist[..., None] > 1e-6, leg / np.maximum(dist[..., None], 1e-9), Uh2)
    C = (dist + L_APPROACH) / V + turn_time(U[None, :, None, :], dirn, cfg) \
        + turn_time(dirn, U[None, None, :, :], cfg)
    # straight continuation along the same heading
    d = R - R[i][None, :, :]                                     # (n, h, 2): R[j,h] - R[i,h]
    proj = np.sum(d * U[None, :, :], axis=-1)
    perp = np.linalg.norm(d - proj[..., None] * U[None, :, :], axis=-1)
    straight = (proj > 0.1) & (perp < 0.2)
    s_cost = np.linalg.norm(d, axis=-1) / V
    diag = np.arange(U.shape[0])
    Cd = C[:, diag, diag]
    C[:, diag, diag] = np.where(straight, np.minimum(Cd, s_cost), Cd)
    return C


_PMM = {}


def pmm_cost(cfg):
    """Physically consistent leg times (pmm.py); cached per (accel, speed)."""
    import pmm
    key = (float(cfg["accel"]), float(V))
    if key not in _PMM:
        _PMM[key] = pmm.Cost(*key)
    return _PMM[key]


def pair_costs(R, A, U, i, cfg=CFG):
    """Time from option (i, h) to every option (j, h2), shape (n, D, D).
    Default model "pmm": true minimum time of a point mass (|a| <= accel, |v| <= V) from
    the release pose R[i,h] (velocity V along h) to the approach pose A[j,h2] (velocity V
    along h2), plus the straight approach. cfg["model"] = "old" gives the v2.1 model."""
    if cfg.get("model", "pmm") == "old":
        return pair_costs_old(R, A, U, i, cfg)
    c = pmm_cost(cfg)
    hs = np.arctan2(U[:, 1], U[:, 0])
    d = A[:, None, :, :] - R[i][None, :, None, :]                    # (n, h, h2, 2)
    h0 = np.broadcast_to(hs[None, :, None], d.shape[:-1])
    k = np.broadcast_to((np.arange(len(hs))[None, None, :] - np.arange(len(hs))[None, :, None])
                        % len(hs), d.shape[:-1])
    return c.move_time(d, h0, k) + L_APPROACH / V


def start_end_costs(R, A, U, cfg=CFG):
    """st[j,h]: from the base (origin) to approach pose A[j,h] plus the approach.
    en[i,h]: from release pose R[i,h] back to the base.
    pmm model: the drone starts and ends hovering at the base."""
    if cfg.get("model", "pmm") == "old":
        d0 = np.linalg.norm(A, axis=-1)
        st = (d0 + L_APPROACH) / V + turn_time(A / np.maximum(d0[..., None], 1e-9), U[None], cfg)
        d1 = np.linalg.norm(R, axis=-1)
        en = d1 / V + turn_time(U[None], -R / np.maximum(d1[..., None], 1e-9), cfg)
        return st, en
    c = pmm_cost(cfg)
    hs = np.broadcast_to(np.arctan2(U[:, 1], U[:, 0])[None], A.shape[:-1])
    return c.from_rest_time(A, hs) + L_APPROACH / V, c.to_rest_time(-R, hs)


def build_costs(targets, hs, off, cfg=CFG):
    U = unit(hs)
    R = targets[:, None, :] - off[None, :, :]
    A = R - L_APPROACH * U[None, :, :]
    C = np.stack([pair_costs(R, A, U, i, cfg) for i in range(len(targets))])
    st, en = start_end_costs(R, A, U, cfg)
    return C, st, en


# ---------------------------------------------------------------- evaluators
def dp_headings(order, C, st, en):
    f = st[order[0]].copy()
    back = []
    for a, b in zip(order[:-1], order[1:]):
        M = f[:, None] + C[a, b]
        back.append(np.argmin(M, axis=0))
        f = M.min(axis=0)
    f = f + en[order[-1]]
    h = int(np.argmin(f))
    total = float(f[h])
    hs = [h]
    for bp in reversed(back):
        h = int(bp[h])
        hs.append(h)
    return total, hs[::-1]


def tour_time(order, heads, C, st, en):
    t = st[order[0], heads[0]]
    for k in range(1, len(order)):
        t += C[order[k - 1], order[k], heads[k - 1], heads[k]]
    return float(t + en[order[-1], heads[-1]])


def travel_headings(order, targets):
    prev, out = np.zeros(2), []
    for i in order:
        d = targets[i] - prev
        out.append(int(round((np.arctan2(d[1], d[0]) % (2 * np.pi)) / (2 * np.pi / D))) % D)
        prev = targets[i]
    return out


# ---------------------------------------------------------------- M2: SA + DP
def sa_dp(order, C, st, en, rng, iters=SA_ITERS):
    cur = list(order)
    cur_t, _ = dp_headings(cur, C, st, en)
    best, best_t, n = list(cur), cur_t, len(cur)
    if n < 4:
        return best, best_t
    temp0 = 0.02 * cur_t / n
    for it in range(iters):
        temp = temp0 * (1 - it / iters) + 1e-9
        cand = list(cur)
        if rng.random() < 0.5:
            i, j = sorted(rng.choice(n, 2, replace=False))
            cand[i:j + 1] = cand[i:j + 1][::-1]
        else:
            k = int(rng.integers(1, 4))
            i = int(rng.integers(0, n - k + 1))
            seg = cand[i:i + k]
            del cand[i:i + k]
            j = int(rng.integers(0, len(cand) + 1))
            cand[j:j] = seg
        t, _ = dp_headings(cand, C, st, en)
        if t < cur_t or rng.random() < np.exp((cur_t - t) / temp):
            cur, cur_t = cand, t
            if t < best_t:
                best, best_t = list(cand), t
    return best, best_t


# ---------------------------------------------------------------- M3: ALNS (GLNS-style)
def best_insertion(site, partial, heads, C, st, en):
    """Cheapest position and heading to insert `site`. Returns (delta, pos, h)."""
    m = len(partial)
    if m == 0:
        tot = st[site] + en[site]
        h = int(np.argmin(tot))
        return float(tot[h]), 0, h
    p_sites = np.array(partial)
    p_heads = np.array(heads)
    # in-costs for positions 0..m (position p = before partial[p])
    in_cost = np.empty((m + 1, D))
    in_cost[0] = st[site]
    in_cost[1:] = C[p_sites, site, p_heads, :]
    out_cost = np.empty((m + 1, D))
    out_cost[:m] = C[site, p_sites, :, p_heads].reshape(m, D)
    out_cost[m] = en[site]
    old = np.empty(m + 1)
    old[0] = st[p_sites[0], p_heads[0]]
    old[1:m] = C[p_sites[:-1], p_sites[1:], p_heads[:-1], p_heads[1:]]
    old[m] = en[p_sites[-1], p_heads[-1]]
    delta = in_cost + out_cost - old[:, None]
    flat = int(np.argmin(delta))
    pos, h = divmod(flat, D)
    return float(delta[pos, h]), pos, h


def alns(order, targets, C, st, en, rng, iters=ALNS_ITERS):
    cur = list(order)
    cur_t, cur_h = dp_headings(cur, C, st, en)
    best, best_t = list(cur), cur_t
    n = len(cur)
    if n < 4:
        return best, best_t
    w = np.ones(3)                      # random, worst, related
    score = np.zeros(3)
    uses = np.zeros(3)
    temp0 = 0.01 * cur_t / n
    for it in range(iters):
        temp = temp0 * (1 - it / iters) + 1e-9
        op = int(rng.choice(3, p=w / w.sum()))
        k = int(rng.integers(2, max(3, min(12, n // 4)) + 1))
        if op == 0:
            rem = list(rng.choice(cur, k, replace=False))
        elif op == 1:
            sav = []
            for p, s in enumerate(cur):
                a = st[s, cur_h[p]] if p == 0 else C[cur[p - 1], s, cur_h[p - 1], cur_h[p]]
                b = en[s, cur_h[p]] if p == n - 1 else C[s, cur[p + 1], cur_h[p], cur_h[p + 1]]
                if p == 0 and p == n - 1:
                    c = 0.0
                elif p == 0:
                    c = st[cur[1], cur_h[1]]
                elif p == n - 1:
                    c = en[cur[p - 1], cur_h[p - 1]]
                else:
                    c = C[cur[p - 1], cur[p + 1], cur_h[p - 1], cur_h[p + 1]]
                sav.append(a + b - c)
            ranks = np.argsort(sav)[::-1]
            pick = sorted(set(int(ranks[int(len(ranks) * rng.random() ** 3)])
                              for _ in range(k * 2)))[:k]
            rem = [cur[p] for p in pick]
        else:
            seed = cur[int(rng.integers(n))]
            d = np.linalg.norm(targets[cur] - targets[seed], axis=1)
            rem = [cur[p] for p in np.argsort(d)[:k]]
        partial = [s for s in cur if s not in rem]
        heads = dp_headings(partial, C, st, en)[1] if partial else []
        for s in rng.permutation(rem):
            _, pos, h = best_insertion(int(s), partial, heads, C, st, en)
            partial.insert(pos, int(s))
            heads.insert(pos, h)
        cand_t, cand_h = dp_headings(partial, C, st, en)
        uses[op] += 1
        if cand_t < cur_t - 1e-9 or rng.random() < np.exp((cur_t - cand_t) / temp):
            score[op] += 2 if cand_t < cur_t else 1
            cur, cur_t, cur_h = partial, cand_t, cand_h
            if cand_t < best_t - 1e-9:
                best, best_t = list(partial), cand_t
                score[op] += 3
        if (it + 1) % 100 == 0:
            w = 0.7 * w + 0.3 * (score / np.maximum(uses, 1) + 0.1)
            score[:] = 0
            uses[:] = 0
    return best, best_t


# ---------------------------------------------------------------- M4: GLKH
def glkh(C, st, en, runs=LKH_RUNS):
    """Noon-Bean transform of the pose GTSP to an asymmetric TSP, solved by LKH."""
    n_sites = C.shape[0]
    n = 1 + n_sites * D
    s = 1000.0                                  # seconds -> ms
    M = int(7e6)
    INF = 2 * M
    mat = np.full((n, n), INF, dtype=np.int64)
    np.fill_diagonal(mat, 0)
    succ = (np.arange(D) + 1) % D
    # base -> any option
    mat[0, 1:] = (np.round(st.reshape(-1) * s) + M).astype(np.int64)
    for i in range(n_sites):
        rows = 1 + i * D + np.arange(D)
        # option k leaves with the cost of its cycle successor (the entry node)
        mat[rows, 0] = (np.round(en[i, succ] * s) + M).astype(np.int64)
        for j in range(n_sites):
            if i == j:
                continue
            cols = 1 + j * D + np.arange(D)
            mat[np.ix_(rows, cols)] = (np.round(C[i, j][succ, :] * s) + M).astype(np.int64)
        # zero-cost arcs around each cluster's cycle
        mat[rows, 1 + i * D + succ] = 0
    tour = elkai.DistanceMatrix(mat.tolist()).solve_tsp(runs=runs)
    if tour[0] != 0:
        k = tour.index(0)
        tour = tour[k:] + tour[1:k + 1]
    order, heads, seen = [], [], set()
    for node in tour[1:-1]:
        site, h = divmod(node - 1, D)
        if site not in seen:                    # first node met = entry = selected heading
            seen.add(site)
            order.append(site)
            heads.append(h)
    contiguous = all(
        len({(node - 1) // D for node in tour[1 + k * D: 1 + (k + 1) * D]}) == 1
        for k in range(n_sites))
    return order, heads, tour_time(order, heads, C, st, en), contiguous


# ---------------------------------------------------------------- experiment
def sorties_nn(sites, capacity):
    remaining, out = list(range(len(sites))), []
    while remaining:
        pos, tour = np.zeros(2), []
        while remaining and len(tour) < capacity:
            d = np.linalg.norm(sites[remaining] - pos, axis=1)
            tour.append(remaining.pop(int(np.argmin(d))))
            pos = sites[tour[-1]]
        out.append(tour)
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(5)
    sites = rng.uniform(5, CFG["field_m"], (CFG["n_sites"], 2))
    methods = ["M0", "M1", "M2", "M3", "M4"]
    rows = []

    for pname, pay in PAYLOADS.items():
        cfg = dict(CFG, ball_density=pay["density"], mass=pay["mass"])
        hs, off = heading_offsets(cfg)
        for cap in CAPACITIES:
            cfg_c = dict(cfg, capacity=cap)
            flight = {m: 0.0 for m in methods}
            runtime = {m: 0.0 for m in methods}
            lkh_ok = True
            over_batt = 0
            groups = sorties_nn(sites, cap)
            for g in groups:
                tg = sites[g]
                C, st, en = build_costs(tg, hs, off, cfg_c)
                nn = list(range(len(g)))
                t = time.time()
                flight["M0"] += tour_time(nn, travel_headings(nn, tg), C, st, en)
                runtime["M0"] += time.time() - t
                t = time.time()
                flight["M1"] += dp_headings(nn, C, st, en)[0]
                runtime["M1"] += time.time() - t
                t = time.time()
                flight["M2"] += sa_dp(nn, C, st, en, rng)[1]
                runtime["M2"] += time.time() - t
                t = time.time()
                _, m3 = alns(nn, tg, C, st, en, rng)
                flight["M3"] += m3
                runtime["M3"] += time.time() - t
                over_batt += int(m3 > CFG["battery_s"])
                t = time.time()
                _, _, m4, ok = glkh(C, st, en)
                flight["M4"] += m4
                runtime["M4"] += time.time() - t
                lkh_ok &= ok
            turnaround = len(groups) * CFG["turnaround_s"]

            for pos_name, pos_std in POS_SCENARIOS.items():
                cfg_p = dict(cfg_c, pos_std=pos_std)
                p_fly, r95 = S.hit_probability("flythrough_comp", WIND, pay["mass"], cfg_p, rng)
                stop = []
                for name in ("stop_drop_5m", "stop_drop_5m_comp"):
                    p, _ = S.hit_probability(name, WIND, pay["mass"], cfg_p, rng)
                    tt, nseed, _ = S.nearest_neighbor_sorties(sites, cfg_p, S.STRATEGIES[name])
                    stop.append(p * nseed / (tt / 3600))
                best_stop = max(stop)
                for m in methods:
                    hph = p_fly * len(sites) / ((flight[m] + turnaround) / 3600)
                    rows.append(dict(payload=pname, capacity=cap, position=pos_name,
                                     method=m, p_hit=round(p_fly, 3), r95_m=round(r95, 2),
                                     flight_min=round(flight[m] / 60, 1),
                                     runtime_s=round(runtime[m], 1),
                                     hits_per_h=round(hph, 1),
                                     best_stop_per_h=round(best_stop, 1),
                                     speedup_vs_stop=round(hph / best_stop, 2),
                                     lkh_feasible=lkh_ok if m == "M4" else "",
                                     sorties_over_battery=over_batt if m == "M3" else ""))
            print(f"done {pname}, tank {cap}")

    with open("planner_v2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'payload':<20} {'tank':>4} {'pos':>4} {'meth':>4} {'P(hit)':>6} "
          f"{'flight':>6} {'run s':>6} {'hits/h':>7} {'stop/h':>7} {'x stop':>6}")
    for r in rows:
        print(f"{r['payload']:<20} {r['capacity']:>4} {r['position']:>4} {r['method']:>4} "
              f"{r['p_hit']:>6} {r['flight_min']:>6} {r['runtime_s']:>6} "
              f"{r['hits_per_h']:>7} {r['best_stop_per_h']:>7} {r['speedup_vs_stop']:>6}")

    # figure: speed-up vs best stop-and-drop, RTK scenario
    labels = {"M0": "M0 no planning", "M1": "M1 DP headings", "M2": "M2 SA+DP",
              "M3": "M3 ALNS (proposed)", "M4": "M4 GLKH baseline"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, pos_name in zip(axes, POS_SCENARIOS):
        xlab, x = [], 0
        for pname in PAYLOADS:
            for cap in CAPACITIES:
                for k, m in enumerate(methods):
                    r = next(r for r in rows if r["payload"] == pname and r["capacity"] == cap
                             and r["position"] == pos_name and r["method"] == m)
                    ax.bar(x + k * 0.16, r["speedup_vs_stop"], width=0.15, color=f"C{k}",
                           label=labels[m] if x == 0 else None)
                xlab.append((x + 0.32, f"{pname.split('_')[0]}\ntank {cap}"))
                x += 1
        ax.axhline(1.0, color="grey", ls="--", lw=1)
        ax.set_xticks([p for p, _ in xlab], [s for _, s in xlab], fontsize=8)
        ax.set_title(f"position: {pos_name}")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("hits/hour vs best stop-and-drop")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig("planner_v2_speedup.png", dpi=150)
    print("\nSaved planner_v2_results.csv and planner_v2_speedup.png")


if __name__ == "__main__":
    main()
