"""
Statistics for the paper (run after planner_v2.py / planner_v3.py exist in the folder).

Experiment A  20 random fields x 2 sites (Chakaria, Nijhum Dwip) x 2 tank sizes (30, 100).
              300 microsites in a 150 m square, Avicennia propagules, GNSS (0.27 m).
              Methods: STOP-LEE (12 s per stop), STOP-IDEAL (decel/accel + 1.5 s settle + 0.3 s
              servo), FLY-NN (in-flight release, no planning), FLY-DP (nearest-neighbour order,
              exact headings), OURS (ALNS + exact headings), GLKH (LKH baseline, tank 30 only).
              Output: hits per hour, ratio to STOP-IDEAL, mean and 95% CI, Wilcoxon tests.
Experiment B  Optimality gaps against the exact optimum (Held-Karp dynamic programming over
              subsets, extended to headings) for 8, 11, 14 and 16 sites, 10 instances each.
Experiment C  Sensitivity at Chakaria, tank 100, 5 fields: turn cost, acceleration, speed,
              release jitter, hover settle, battery swap time, wind.

Run:  python experiments.py        (about 20-30 minutes on 2 cores)
      python experiments.py --figures-only   (redraw figures from the saved CSVs)
      python experiments.py --best           (Experiment A again, adding the final planner
                                              from planner_best.py; about 30-60 minutes)
      python experiments.py --best --fields 1 (quick check that everything works)
      add --workers 4 to use 4 processes (default 2; each needs about 300 MB of RAM)
Outputs: exp_fields.csv, exp_summary.csv, exp_gaps.csv, exp_sensitivity.csv,
         fig_fields.png, fig_gaps.png, fig_sensitivity.png
"""

import csv
import time
import multiprocessing as mp
import numpy as np
import seeding_sim as S
import planner_v2 as P2
import planner_v3 as P3

N_FIELDS = 20
WORKERS = 2          # parallel processes; raise with --workers N if your PC has plenty of RAM
N_SITES = 300
FIELD = 150.0
CAPS = [30, 100]
SITES = {k: v["u10"] for k, v in P3.SITES.items()}
PAY = P3.AVICENNIA
V_STOP = 5.0
ALNS_ITERS = 3000
D = P2.D

# fixed colour per method (categorical slots in fixed order; reference = neutral grey)
COL = {"BEST": "#257de0", "OURS": "#6a4ce2", "GLKH": "#f47230", "FLY-NN": "#00b894", "FLY-DP": "#f2a600",
       "SA-DP": "#ee7fac", "STOP-LEE": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def base_cfg(**kw):
    c = dict(P3.CFG, ball_density=PAY["density"], mass=PAY["mass"])
    c.update(kw)
    return c


def t_stop_ideal(cfg):
    return V_STOP / cfg["accel"] + cfg["hover_settle"] + 0.3


def set_speed(v):
    P2.V = v
    P3.V = v
    S.STRATEGIES["flythrough_comp"].update(cruise=v, v_rel=v)


def field(seed):
    return np.random.default_rng(1000 + seed).uniform(5, FIELD, (N_SITES, 2))


def stop_flight(groups, sites, t_stop, cfg=None):
    """Stop-and-drop flight time. t_stop given: legs at cruise speed plus a fixed cost per
    stop (STOP-LEE, Lee's measured 12 s). t_stop None: true minimum-time rest-to-rest
    legs (|a| <= accel, |v| <= V) plus the hover hold (settle + servo) - STOP-IDEAL."""
    if t_stop is None:
        c = P2.pmm_cost(cfg or base_cfg())
        hold = (cfg or base_cfg())["hover_settle"] + 0.3
    total = 0.0
    for g in groups:
        pts = np.vstack([np.zeros(2), sites[g], np.zeros(2)])
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if t_stop is None:
            total += float(c.rest_to_rest(d).sum()) + hold * len(g)
        else:
            total += float(d.sum()) / V_STOP + t_stop * len(g)
    return total


def plan_fly(sites, cap, u10, cfg, rng, glkh=False, iters=ALNS_ITERS):
    hs, off = P3.offsets(u10, PAY, cfg)
    groups = P2.sorties_nn(sites, cap)
    out = {"FLY-NN": 0.0, "FLY-DP": 0.0, "OURS": 0.0}
    run = {"OURS": 0.0}
    if glkh:
        out["GLKH"], run["GLKH"] = 0.0, 0.0
    for g in groups:
        tg = sites[g]
        C, st, en = P2.build_costs(tg, hs, off, cfg)
        order = list(range(len(g)))
        out["FLY-NN"] += P2.tour_time(order, P2.travel_headings(order, tg), C, st, en)
        out["FLY-DP"] += P2.dp_headings(order, C, st, en)[0]
        t0 = time.time()
        out["OURS"] += P2.alns(order, tg, C, st, en, rng, iters=iters)[1]
        run["OURS"] += time.time() - t0
        if glkh:
            t0 = time.time()
            out["GLKH"] += P2.glkh(C, st, en)[2]
            run["GLKH"] += time.time() - t0
    return groups, out, run


def stop_route(tg, cfg):
    """Best visiting order for a stopping drone in one sortie: LKH on the exact minimum-time
    rest-to-rest leg times (start and end at the take-off point), kept only if it beats the
    nearest-neighbour order. Returns (flight time incl. holds, order)."""
    import elkai
    c = P2.pmm_cost(cfg)
    hold = cfg["hover_settle"] + 0.3
    P = np.vstack([np.zeros(2), tg])
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    T = c.rest_to_rest(D)

    def cost(order):
        idx = [0] + [i + 1 for i in order] + [0]
        return float(sum(T[a, b] for a, b in zip(idx[:-1], idx[1:])))
    nn = list(range(len(tg)))
    best_o, best_t = nn, cost(nn)
    if len(tg) > 2:
        tour = elkai.solve_int_matrix(np.round(T * 1000).astype(int).tolist())
        k = tour.index(0)
        tour = tour[k:] + tour[:k]
        for o in ([i - 1 for i in tour[1:]], [i - 1 for i in tour[1:]][::-1]):
            t = cost(o)
            if t < best_t:
                best_o, best_t = o, t
    return best_t + hold * len(tg), best_o


def stop_ideal(sites, cap, cfg):
    """STOP-IDEAL with its own planning, as fair as BEST gets: the same candidate sortie
    partitions as BEST (nearest-neighbour chunks and three wedge cuts), each sortie ordered
    by LKH on exact rest-to-rest times; the partition with the least flight time is kept.
    The partition is chosen by flight time plus turnarounds, as for BEST.
    Returns (flight time s, list of sorties as ordered site indices)."""
    import planner_best as PB
    best = None
    for groups in PB.candidate_partitions(sites, cap).values():
        tot, ordered = 0.0, []
        for g in groups:
            t, o = stop_route(sites[g], cfg)
            tot += t
            ordered.append([g[i] for i in o])
        obj = tot + len(groups) * cfg["turnaround_s"]
        if best is None or obj < best[2]:
            best = (tot, ordered, obj)
    return best[0], best[1]


# ------------------------------------------------------------------ experiment A
def task_A(args):
    seed, site, cap, best_mode = args
    rng = np.random.default_rng(seed * 7 + cap)
    cfg = base_cfg(capacity=cap)
    sites = field(seed)
    groups, flight, run = plan_fly(sites, cap, SITES[site], cfg, rng,
                                   glkh=(cap == 30 and not best_mode))
    flight["STOP-LEE"] = stop_flight(groups, sites, 12.0)
    t_si, g_si = stop_ideal(sites, cap, cfg)
    flight["STOP-IDEAL"] = t_si
    sorties = {m: len(groups) for m in flight}
    sorties["STOP-IDEAL"] = len(g_si)
    if best_mode:
        import planner_best as PB
        hs, off = P3.offsets(SITES[site], PAY, cfg)
        t0 = time.time()
        b = PB.best_plan(sites, cap, hs, off, cfg, rng)
        run["BEST"] = time.time() - t0
        flight["BEST"] = b["flight"]
        sorties["BEST"] = len(b["groups"])
    return dict(seed=seed, site=site, cap=cap, sorties=sorties, flight=flight, run=run)


def hit_probs(u10, cfg, rng):
    return dict(
        fly=S.hit_probability("flythrough_comp", u10, PAY["mass"], cfg, rng)[0],
        stop_comp=S.hit_probability("stop_drop_5m_comp", u10, PAY["mass"], cfg, rng)[0],
        stop_plain=S.hit_probability("stop_drop_5m", u10, PAY["mass"], cfg, rng)[0])


def hits_per_hour(method, flight, sorties, p, turnaround):
    prob = p["fly"] if method not in ("STOP-LEE", "STOP-IDEAL") else \
        (p["stop_plain"] if method == "STOP-LEE" else p["stop_comp"])
    return prob * N_SITES / ((flight + sorties * turnaround) / 3600)


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
    return m, m - h, m + h


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def experiment_A(pool, best_mode=False):
    """Each finished field run is saved at once to a cache file, so an interrupted run
    continues where it stopped when started again."""
    import json
    import os
    from scipy import stats
    cache = "exp_A_cache_best.jsonl" if best_mode else "exp_A_cache.jsonl"
    done = {}
    if os.path.exists(cache):
        for line in open(cache):
            if line.strip():
                r = json.loads(line)
                done[(r["seed"], r["site"], r["cap"])] = r
    all_tasks = [(s, site, cap) for site in SITES for cap in CAPS for s in range(N_FIELDS)]
    tasks = [(s, site, cap, best_mode) for (s, site, cap) in all_tasks if (s, site, cap) not in done]
    res = [done[t] for t in all_tasks if t in done]
    print(f"  {len(res)} field runs already saved, {len(tasks)} to go", flush=True)
    with open(cache, "a") as f:
        for k, r in enumerate(pool.imap_unordered(task_A, tasks), 1):
            r = _plain(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            res.append(r)
            print(f"  field runs done: {len(res)}/{len(all_tasks)}", flush=True)
    rng = np.random.default_rng(99)
    probs = {site: hit_probs(u, base_cfg(n_drops=6000), rng) for site, u in SITES.items()}
    rows, summary = [], []
    for site in SITES:
        for cap in CAPS:
            rr = sorted([r for r in res if r["site"] == site and r["cap"] == cap],
                        key=lambda r: r["seed"])
            methods = [m for m in ("STOP-LEE", "FLY-NN", "FLY-DP", "OURS", "GLKH", "BEST")
                       if m in rr[0]["flight"]]
            per = {m: [] for m in methods + ["STOP-IDEAL"]}
            for r in rr:
                hph = {m: hits_per_hour(m, r["flight"][m], r["sorties"][m], probs[site],
                                        P3.CFG["turnaround_s"]) for m in r["flight"]}
                for m in hph:
                    per[m].append(hph[m])
                rows.append(dict(site=site, cap=cap, seed=r["seed"],
                                 **{f"hph_{m}": round(v, 1) for m, v in hph.items()},
                                 **{f"flight_min_{m}": round(v / 60, 2) for m, v in r["flight"].items()},
                                 **{f"runtime_s_{m}": round(v, 2) for m, v in r["run"].items()}))
            ref = np.array(per["STOP-IDEAL"])
            for m in methods:
                ratio = np.array(per[m]) / ref
                mean, lo, hi = ci95(ratio)
                p_w = stats.wilcoxon(np.array(per[m]), ref).pvalue if m != "STOP-LEE" else np.nan
                summary.append(dict(site=site, cap=cap, method=m, ratio_mean=round(mean, 3),
                                    ci_low=round(lo, 3), ci_high=round(hi, 3),
                                    ratio_min=round(ratio.min(), 3), ratio_max=round(ratio.max(), 3),
                                    wilcoxon_p_vs_stop_ideal=p_w))
            if "GLKH" in per and "BEST" not in per:
                gap = 100 * (np.array([r["flight"]["OURS"] for r in rr]) /
                             np.array([r["flight"]["GLKH"] for r in rr]) - 1)
                mean, lo, hi = ci95(gap)
                rt_o = np.mean([r["run"]["OURS"] for r in rr])
                rt_g = np.mean([r["run"]["GLKH"] for r in rr])
                summary.append(dict(site=site, cap=cap, method="OURS vs GLKH flight time gap %",
                                    ratio_mean=round(mean, 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                                    ratio_min=round(gap.min(), 2), ratio_max=round(gap.max(), 2),
                                    wilcoxon_p_vs_stop_ideal=f"runtime OURS {rt_o:.1f} s, GLKH {rt_g:.1f} s"))
            if "BEST" in per:
                imp = 100 * (1 - np.array([r["flight"]["BEST"] for r in rr]) /
                             np.array([r["flight"]["OURS"] for r in rr]))
                mean, lo, hi = ci95(imp)
                rt_b = np.mean([r["run"]["BEST"] for r in rr])
                summary.append(dict(site=site, cap=cap, method="BEST flight time saved vs OURS %",
                                    ratio_mean=round(mean, 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                                    ratio_min=round(imp.min(), 2), ratio_max=round(imp.max(), 2),
                                    wilcoxon_p_vs_stop_ideal=f"runtime BEST {rt_b:.1f} s per field"))
    return rows, summary


# ------------------------------------------------------------------ experiment B
def held_karp(C, st, en):
    """Exact optimum of the pose GTSP for one sortie (start and end at the base)."""
    n = C.shape[0]
    full = 1 << n
    dp = np.full((full, n, D), np.inf)
    for j in range(n):
        dp[1 << j, j] = st[j]
    for mask in range(1, full):
        if mask & (mask - 1) == 0:
            continue
        members = [j for j in range(n) if mask >> j & 1]
        for j in members:
            prev = [i for i in members if i != j]
            vals = dp[mask ^ (1 << j), prev][:, :, None] + C[prev, j]
            dp[mask, j] = vals.min(axis=(0, 1))
    return float((dp[full - 1] + en).min())


def task_B(args):
    n, k = args
    rng = np.random.default_rng(500 + 31 * n + k)
    cfg = base_cfg()
    sites = rng.uniform(5, 60, (n, 2))
    hs, off = P3.offsets(SITES["Chakaria"], PAY, cfg)
    C, st, en = P2.build_costs(sites, hs, off, cfg)
    order = P2.sorties_nn(sites, n)[0]
    order = [int(i) for i in order]
    t0 = time.time()
    opt = held_karp(C, st, en)
    t_opt = time.time() - t0
    out = dict(n=n, instance=k, optimum_s=round(opt, 2), exact_runtime_s=round(t_opt, 2))
    vals = {
        "FLY-NN": P2.tour_time(order, P2.travel_headings(order, sites), C, st, en),
        "FLY-DP": P2.dp_headings(order, C, st, en)[0],
        "SA-DP": P2.sa_dp(order, C, st, en, rng)[1],
        "OURS": P2.alns(order, sites, C, st, en, rng, iters=ALNS_ITERS)[1],
        "GLKH": P2.glkh(C, st, en)[2],
    }
    import planner_best as PB
    vals["BEST"] = PB.best_plan(sites, n, hs, off, cfg, rng)["flight"]
    for m, v in vals.items():
        out[f"gap_{m}"] = round(100 * (v / opt - 1), 3)
    return out


def experiment_B(pool):
    return pool.map(task_B, [(n, k) for n in (8, 11, 14, 16) for k in range(10)])


# ------------------------------------------------------------------ experiment C
SENS = {
    "accel": [2.0, 3.0, 5.0],
    "speed": [3.0, 4.0, 5.0, 6.0],
    "release_jitter": [0.01, 0.02, 0.05, 0.10],
    "hover_settle": [0.5, 1.5, 3.0],
    "turnaround_s": [60, 180, 300],
    "wind_u10": [2.0, 5.2, 7.4, 10.0],
}
SENS_LABEL = {"accel": "Acceleration (m/s²)",
              "speed": "Flight speed (m/s)", "release_jitter": "Release timing jitter (s)",
              "hover_settle": "Hover settle time (s)", "turnaround_s": "Battery swap time (s)",
              "wind_u10": "Wind at 10 m (m/s)"}
DEFAULTS = dict(accel=3.0, speed=5.0, release_jitter=0.02,
                hover_settle=1.5, turnaround_s=180, wind_u10=5.2)
SENS_CAP = 30


def task_C(args):
    import planner_best as PB
    param, value, seed = args
    p = dict(DEFAULTS)
    p[param] = value
    set_speed(p["speed"])
    cfg = base_cfg(accel=p["accel"], release_jitter=p["release_jitter"],
                   hover_settle=p["hover_settle"], turnaround_s=p["turnaround_s"],
                   capacity=SENS_CAP, n_drops=3000)
    rng = np.random.default_rng(seed + 77)
    sites = field(seed)
    hs, off = P3.offsets(p["wind_u10"], PAY, cfg)
    groups = P2.sorties_nn(sites, SENS_CAP)
    flight = {"FLY-NN": 0.0}
    for g in groups:
        tg = sites[g]
        C, st, en = P2.build_costs(tg, hs, off, cfg)
        o = list(range(len(g)))
        flight["FLY-NN"] += P2.tour_time(o, P2.travel_headings(o, tg), C, st, en)
    t_si, g_si = stop_ideal(sites, SENS_CAP, cfg)
    flight["STOP-IDEAL"] = t_si
    b = PB.best_plan(sites, SENS_CAP, hs, off, cfg, rng)
    flight["BEST"] = b["flight"]
    probs = hit_probs(p["wind_u10"], cfg, rng)
    k_of = {"BEST": len(b["groups"]), "FLY-NN": len(groups), "STOP-IDEAL": len(g_si)}
    hph = {m: hits_per_hour(m, flight[m], k_of[m],
                            probs, p["turnaround_s"]) for m in ("BEST", "FLY-NN", "STOP-IDEAL")}
    set_speed(5.0)
    return dict(param=param, value=value, seed=seed,
                ratio_BEST=hph["BEST"] / hph["STOP-IDEAL"],
                ratio_FLY_NN=hph["FLY-NN"] / hph["STOP-IDEAL"])


def experiment_C(pool):
    tasks = [(k, v, s) for k, vals in SENS.items() for v in vals for s in range(3)]
    return pool.map(task_C, tasks)


# ------------------------------------------------------------------ figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_fields(rows, name="fig_fields.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ["STOP-LEE", "FLY-NN", "FLY-DP", "GLKH", "OURS", "BEST"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    for ax, (site, cap) in zip(axes, [(s, c) for s in SITES for c in CAPS]):
        rr = [r for r in rows if r["site"] == site and r["cap"] == cap]
        ref = np.array([r["hph_STOP-IDEAL"] for r in rr])
        x = 0
        ticks = []
        for m in methods:
            key = f"hph_{m}"
            if key not in rr[0] or rr[0][key] == "":
                continue
            ratio = np.array([r[key] for r in rr]) / ref
            mean, lo, hi = ci95(ratio)
            jitter = np.linspace(-0.12, 0.12, len(ratio))
            ax.scatter(x + jitter, ratio, s=10, color=COL[m], alpha=0.35, lw=0)
            ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", ms=7,
                        color=COL[m], ecolor=COL[m], elinewidth=2, capsize=0,
                        mec="white", mew=1.5)
            ticks.append((x, {"OURS": "ALNS", "BEST": "BEST"}.get(m, m)))
            x += 1
        ax.axhline(1.0, color=INK2, ls="--", lw=1)
        ax.text(-0.25, 1.03, "ideal stop-and-drop = 1", fontsize=7, color=INK2,
                va="bottom", ha="left")
        ax.set_xticks([t for t, _ in ticks], [m for _, m in ticks], rotation=35,
                      ha="right", fontsize=8)
        ax.set_title(f"{site}, tank {cap}", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("seeds on target per hour\n(relative to ideal stop-and-drop)",
                       fontsize=8, color=INK)
    pass  # no title inside the figure (journal style)
    fig.tight_layout()
    fig.savefig(name, dpi=200)


def fig_gaps(gaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = sorted({int(g["n"]) for g in gaps})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    panels = [(axes[0], ["FLY-NN", "FLY-DP", "SA-DP", "GLKH", "OURS", "BEST"], "All methods"),
              (axes[1], ["SA-DP", "GLKH", "OURS", "BEST"], "Zoom: the search methods")]
    for ax, methods, title in panels:
        for m in methods:
            means, los, his = [], [], []
            for n in ns:
                mean, lo, hi = ci95([float(g[f"gap_{m}"]) for g in gaps if int(g["n"]) == n])
                means.append(mean)
                los.append(mean - lo)
                his.append(hi - mean)
            ax.errorbar(ns, means, yerr=[los, his], marker="o", ms=6, lw=2, capsize=0,
                        color=COL[m], mec="white", mew=1.2, label={"OURS": "ALNS"}.get(m, m))
        ax.set_xticks(ns)
        ax.set_xlabel("sites in the sortie", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        style(ax)
    axes[0].set_ylabel("gap to exact optimum (%)", fontsize=8, color=INK)
    pass  # no title inside the figure (journal style)
    fig.tight_layout()
    fig.savefig("fig_gaps.png", dpi=200)


def fig_sensitivity(sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    params = list(SENS)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
    for ax, prm in zip(axes.flat, params):
        for key, m in (("ratio_BEST", "BEST"), ("ratio_FLY_NN", "FLY-NN")):
            xs, mean, lo, hi = [], [], [], []
            for v in SENS[prm]:
                vals = [s[key] for s in sens if s["param"] == prm and s["value"] == v]
                xs.append(v)
                mean.append(np.mean(vals))
                lo.append(np.mean(vals) - np.min(vals))
                hi.append(np.max(vals) - np.mean(vals))
            ax.errorbar(xs, mean, yerr=[lo, hi], marker="o", ms=5, lw=2, capsize=0,
                        color=COL[m], mec="white", mew=1, label=m)
        ax.axhline(1.0, color=INK2, ls="--", lw=1)
        ax.axvline(DEFAULTS[prm], color=GRID, lw=6, zorder=0)
        ax.set_title(SENS_LABEL[prm], fontsize=9, color=INK)
        style(ax)
    axes[0, 0].set_ylabel("relative to ideal stop-and-drop", fontsize=8, color=INK)
    axes[1, 0].set_ylabel("relative to ideal stop-and-drop", fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=7, frameon=False)
    pass  # no title inside the figure (journal style)
    fig.tight_layout()
    fig.savefig("fig_sensitivity.png", dpi=200)


def write(name, rows):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        gaps = experiment_B(pool)
        write("exp_gaps.csv", gaps)
        fig_gaps(gaps)
        print(f"B done ({time.time() - t0:.0f} s)", flush=True)
        rows, summary = experiment_A(pool)
        write("exp_fields.csv", rows)
        write("exp_summary.csv", summary)
        fig_fields(rows)
        print(f"A done ({time.time() - t0:.0f} s)", flush=True)
        sens = experiment_C(pool)
        write("exp_sensitivity.csv", sens)
        fig_sensitivity(sens)
        print(f"C done ({time.time() - t0:.0f} s)", flush=True)
    for s in summary:
        print(s)


def main_BC():
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        gaps = experiment_B(pool)
        write("exp_gaps.csv", gaps)
        fig_gaps(gaps)
        print(f"B done ({time.time() - t0:.0f} s)", flush=True)
        sens = experiment_C(pool)
        write("exp_sensitivity.csv", sens)
        fig_sensitivity(sens)
        print(f"C done ({time.time() - t0:.0f} s)", flush=True)


def figures_only():
    def num(r):
        out = {}
        for k, v in r.items():
            try:
                out[k] = float(v) if v not in ("", "nan") else v
            except ValueError:
                out[k] = v
        return out
    rows = [num(r) for r in csv.DictReader(open("exp_fields.csv"))]
    for r in rows:
        r["cap"] = int(r["cap"])
    fig_fields(rows)
    fig_gaps([num(r) for r in csv.DictReader(open("exp_gaps.csv"))])
    sens = [num(r) for r in csv.DictReader(open("exp_sensitivity.csv"))]
    fig_sensitivity(sens)


def main_best():
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        rows, summary = experiment_A(pool, best_mode=True)
    write("exp_fields_best.csv", rows)
    write("exp_summary_best.csv", summary)
    for r in rows:
        r["cap"] = int(r["cap"])
    fig_fields(rows, "fig_fields_best.png")
    print(f"done in {(time.time() - t0) / 60:.0f} min")
    for s in summary:
        print(s)


if __name__ == "__main__":
    import os
    import sys
    if os.environ.get("MP_SPAWN"):              # test the Windows way of starting workers
        mp.set_start_method("spawn", force=True)
    if "--workers" in sys.argv:
        WORKERS = int(sys.argv[sys.argv.index("--workers") + 1])
    if "--fields" in sys.argv:
        N_FIELDS = int(sys.argv[sys.argv.index("--fields") + 1])
    if "--figures-only" in sys.argv:
        figures_only()
    elif "--best" in sys.argv:
        main_best()
    elif "--bc" in sys.argv:
        main_BC()
    else:
        main()
