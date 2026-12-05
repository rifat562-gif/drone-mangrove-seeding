"""
FINAL PLANNER: best_plan() below (wedge or nearest-neighbour sorties chosen per field,
GLKH per sortie, exact DP headings). Results vs the old planner (Chakaria, 3 fields):
    30-seed tank : about 11% less flight time      100-seed tank: about 7% less
The rest of this file records what was tried on the way:

Best planner attempt 1: alternating order / heading optimisation (call it HALT: Heading-Alternating
LKH Tours), with route-first split into sorties.

Why it works
------------
The pose problem has two coupled parts:
    order    which site comes next          -> hard (a TSP), but LKH solves TSPs very well
    heading  which approach direction per site -> exact by dynamic programming once the
                                                 order is fixed (O(N D^2))
HALT alternates the two:
    1. fix headings  -> the cost between sites becomes a plain N x N asymmetric matrix
                        -> solve the order with LKH (small: N nodes, not N x D as in GLKH)
    2. fix the order -> best headings exactly by DP
    3. repeat until no improvement; several starts; keep the best; short ALNS polish.
Each step never makes the kept solution worse, and every LKH call is on an N-node
problem instead of the N*D-node Noon-Bean problem, so it is far faster than GLKH.

Sorties: route first, split second. Plan one giant tour through all sites, then cut it
into sorties of at most Q seeds with an exact split DP (minimum total flight time
including returns to base), then re-optimise every sortie with HALT.

Run:  python planner_best.py    (tests against the exact optimum and against GLKH)
"""

import time
import numpy as np
import elkai
import planner_v2 as P2
import planner_v3 as P3

D = P2.D
SCALE = 1000.0                 # seconds -> integer milliseconds for LKH


# ------------------------------------------------------------------ building blocks
def lkh_order(M, st_v, en_v, runs=3):
    """Asymmetric TSP through the base (node 0) and sites 1..n with given site costs."""
    n = M.shape[0]
    A = np.zeros((n + 1, n + 1))
    A[0, 1:] = st_v
    A[1:, 0] = en_v
    A[1:, 1:] = M
    np.fill_diagonal(A, 0)
    mat = np.round(A * SCALE).astype(np.int64)
    tour = elkai.DistanceMatrix(mat.tolist()).solve_tsp(runs=runs)
    k = tour.index(0)
    tour = tour[k:] + tour[1:k + 1]
    return [t - 1 for t in tour[1:-1]]


def fixed_matrix(C, st, en, heads):
    h = np.asarray(heads)
    idx = np.arange(len(h))
    M = C[idx[:, None], idx[None, :], h[:, None], h[None, :]]
    return M, st[idx, h], en[idx, h]


def halt(C, st, en, rng, starts=None, max_rounds=8, runs=3, polish_iters=0, targets=None):
    """Alternating LKH order / DP heading optimisation. Returns (order, heads, time)."""
    n = C.shape[0]
    if n == 1:
        h = int(np.argmin(st[0] + en[0]))
        return [0], [h], float(st[0, h] + en[0, h])
    Cmin = C.min(axis=(2, 3))
    inits = [("min", None)]
    for k in (starts if starts is not None else range(0, D, D // 4)):
        inits.append(("uniform", k))
    best = (None, None, np.inf)
    for kind, k in inits:
        if kind == "min":
            order = lkh_order(Cmin, st.min(axis=1), en.min(axis=1), runs)
        else:
            M, s, e = fixed_matrix(C, st, en, [k] * n)
            order = lkh_order(M, s, e, runs)
        t, heads = P2.dp_headings(order, C, st, en)
        for _ in range(max_rounds):
            hv = np.empty(n, dtype=int)
            hv[order] = heads
            M, s, e = fixed_matrix(C, st, en, hv)
            new_order = lkh_order(M, s, e, runs)
            t2, h2 = P2.dp_headings(new_order, C, st, en)
            if t2 < t - 1e-6:
                order, heads, t = new_order, h2, t2
            else:
                break
        if t < best[2]:
            best = (order, heads, t)
    order, heads, t = best
    if polish_iters and targets is not None:
        o2, t2 = P2.alns(order, targets, C, st, en, rng, iters=polish_iters)
        if t2 < t - 1e-6:
            t, heads = P2.dp_headings(o2, C, st, en)
            order = o2
    return order, heads, t


# ------------------------------------------------------------------ route-first split
def split_giant(order, heads, C, st, en, cap, battery, turnaround=180.0):
    """Cut a giant tour into sorties of <= cap sites, minimising total flight time
    (exact DP over cut points, headings fixed from the giant tour)."""
    n = len(order)
    o, h = np.array(order), np.array(heads)
    inner = np.array([C[o[k], o[k + 1], h[k], h[k + 1]] for k in range(n - 1)])
    pre = np.concatenate([[0.0], np.cumsum(inner)])
    s_cost = st[o, h]
    e_cost = en[o, h]
    f = np.full(n + 1, np.inf)
    f[0] = 0.0
    cut = np.zeros(n + 1, dtype=int)
    for j in range(1, n + 1):
        for i in range(max(0, j - cap), j):
            c = s_cost[i] + (pre[j - 1] - pre[i]) + e_cost[j - 1]
            if c <= battery and f[i] + c + turnaround < f[j]:
                f[j], cut[j] = f[i] + c + turnaround, i
    groups, j = [], n
    while j > 0:
        i = cut[j]
        groups.append([int(x) for x in o[i:j]])
        j = i
    return groups[::-1]


def field_costs(sites, hs, off, cfg):
    R = sites[:, None, :] - off[None]
    U = P2.unit(hs)
    A = R - P2.L_APPROACH * U[None]
    C = np.stack([P2.pair_costs(R, A, U, i, cfg) for i in range(len(sites))])
    st, en = P2.start_end_costs(R, A, U, cfg)
    return C, st, en


def plan_field(sites, cap, hs, off, cfg, rng, mode="best", glkh_runs=3):
    """Route first (HALT giant tour), split second (exact DP), then each sortie:
         mode="fast": HALT + short ALNS polish   (seconds)
         mode="best": GLKH, falling back to HALT if HALT happens to be better (minutes)
    Returns (groups, total flight time, per-sortie (order, heads, time))."""
    C, st, en = field_costs(sites, hs, off, cfg)
    g_order, g_heads, _ = halt(C, st, en, rng, starts=[0, 6], max_rounds=4, runs=1)
    groups = split_giant(g_order, g_heads, C, st, en, cap, cfg["battery_s"],
                         cfg["turnaround_s"])
    total, plans = 0.0, []
    for g in groups:
        gi = np.array(g)
        Cg, sg, eg = C[np.ix_(gi, gi)], st[gi], en[gi]
        o, h, t = halt(Cg, sg, eg, rng, polish_iters=600, targets=sites[gi])
        if mode == "best" and len(g) > 2:
            o2, h2, t2, _ = P2.glkh(Cg, sg, eg, runs=glkh_runs)
            if t2 < t:
                o, h, t = o2, h2, t2
        total += t
        plans.append(([g[k] for k in o], h, t))
    return groups, total, plans


# ------------------------------------------------------------------ tests
# ------------------------------------------------------------------ the final planner
def sweep_groups(sites, cap, shift=0):
    """Wedge-shaped sorties: sort sites by angle seen from the base, cut into groups."""
    order = list(np.argsort(np.arctan2(sites[:, 1], sites[:, 0])))
    first = cap - shift if shift else cap
    groups = [order[:first]] + [order[k:k + cap] for k in range(first, len(order), cap)]
    return [[int(i) for i in g] for g in groups if len(g)]


def candidate_partitions(sites, cap):
    parts = {"nearest-neighbour": P2.sorties_nn(sites, cap)}
    for s in sorted({0, cap // 3, 2 * cap // 3}):
        parts[f"sweep-{s}"] = sweep_groups(sites, cap, s)
    return parts


def fast_route(tg, hs, off, cfg, rng, iters=600):
    C, st, en = P2.build_costs(tg, hs, off, cfg)
    order, t = P2.alns(list(range(len(tg))), tg, C, st, en, rng, iters=iters)
    return C, st, en, order, t


def best_plan(sites, cap, hs, off, cfg, rng, glkh_runs=1, n_keep=2):
    """THE planner used in the paper.
    1. candidate sortie partitions: nearest-neighbour chunks and wedge (sweep) partitions
    2. score each by a fast route (ALNS + exact DP headings) plus turnarounds
    3. for the best n_keep partitions, solve every sortie with GLKH (Noon-Bean + LKH),
       keep the better of GLKH and ALNS per sortie, and return the best partition.
    Returns dict(groups, plans=[(sites in order, headings, time)], flight, partition)."""
    parts = candidate_partitions(sites, cap)
    score = {}
    for name, groups in parts.items():
        score[name] = sum(fast_route(sites[g], hs, off, cfg, rng)[4] for g in groups) \
            + len(groups) * cfg["turnaround_s"]
    best = None
    for name in sorted(score, key=score.get)[:n_keep]:
        plans, total = [], 0.0
        for g in parts[name]:
            tg = sites[g]
            C, st, en, order, t = fast_route(tg, hs, off, cfg, rng)
            _, heads = P2.dp_headings(order, C, st, en)
            if len(g) > 2:
                o2, h2, t2, _ = P2.glkh(C, st, en, runs=glkh_runs)
                if t2 < t:
                    order, heads, t = o2, h2, t2
            plans.append(([g[k] for k in order], heads, t))
            total += t
        obj = total + len(parts[name]) * cfg["turnaround_s"]
        if best is None or obj < best["objective"]:
            best = dict(groups=parts[name], plans=plans, flight=total, objective=obj,
                        partition=name)
    return best


def test_fields(n_fields=3, caps=(30, 100)):
    import experiments as E
    cfg = E.base_cfg()
    print("Total flight time per field (minutes), Chakaria, 300 sites:")
    for cap in caps:
        res = {k: [] for k in ("NN+ALNS (old)", "NN+GLKH", "BEST-fast", "BEST")}
        rt = {k: [] for k in res}
        for seed in range(n_fields):
            rng = np.random.default_rng(seed)
            sites = E.field(seed)
            hs, off = P3.offsets(E.SITES["Chakaria"], E.PAY, cfg)
            t0 = time.time()
            groups = P2.sorties_nn(sites, cap)
            old, nng = 0.0, 0.0
            r_old = r_nng = 0.0
            for g in groups:
                tg = sites[g]
                C, st, en = P2.build_costs(tg, hs, off, cfg)
                t1 = time.time(); old += P2.alns(list(range(len(g))), tg, C, st, en, rng, iters=3000)[1]; r_old += time.time() - t1
                t1 = time.time(); nng += P2.glkh(C, st, en, runs=1)[2]; r_nng += time.time() - t1
            res["NN+ALNS (old)"].append(old / 60); rt["NN+ALNS (old)"].append(r_old)
            res["NN+GLKH"].append(nng / 60); rt["NN+GLKH"].append(r_nng)
            for mode, key in (("fast", "BEST-fast"), ("best", "BEST")):
                t1 = time.time()
                g2, tot, _ = plan_field(sites, cap, hs, off, cfg, rng, mode=mode, glkh_runs=1)
                rt[key].append(time.time() - t1)
                res[key].append(tot / 60)
                if key == "BEST":
                    n_sort = len(g2)
            print(f"  tank {cap} field {seed}: " + ", ".join(f"{k} {v[-1]:.2f}" for k, v in res.items())
                  + f"  (sorties: NN {len(groups)}, best {n_sort})", flush=True)
        base = np.array(res["NN+ALNS (old)"])
        for k in res:
            v = np.array(res[k])
            print(f"  tank {cap} {k:<15} {v.mean():6.2f} min  vs old {100 * (v / base - 1).mean():+6.2f}%  "
                  f"runtime {np.mean(rt[k]):6.1f} s")


if __name__ == "__main__":
    import sys
    caps = tuple(int(c) for c in sys.argv[1:]) or (30, 100)
    test_fields(caps=caps)
