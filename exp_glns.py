"""
Experiment D: our per-sortie routing vs the published GLNS solver (Smith and Imeson 2017).

For each field, BEST plans as usual (same random settings as experiments.py --best). Then every
sortie of BEST's partition is re-solved by GLNS (default mode; also slow mode for tank 30), so the
only difference is the routing solver. Also adds GLNS to the Held-Karp gap instances.

    python exp_glns.py            -> exp_glns_fields.csv, exp_glns_gaps.csv, printed summary
Each finished field is saved at once in exp_glns_cache.jsonl (restart continues).
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

import experiments as E
import glns_bridge as G
import planner_best as PB
import planner_v2 as P2
import planner_v3 as P3

CACHE = "exp_glns_cache.jsonl"
JOBS = ([(s, site, 30) for site in E.SITES for s in range(20)] +
        [(s, site, 100) for site in E.SITES for s in range(10)])


def task(args):
    seed, site, cap = args
    rng = np.random.default_rng(seed * 7 + cap)
    cfg = E.base_cfg(capacity=cap)
    sites = E.field(seed)
    hs, off = P3.offsets(E.SITES[site], E.PAY, cfg)
    t0 = time.time()
    b = PB.best_plan(sites, cap, hs, off, cfg, rng)
    t_best = time.time() - t0
    inst = []
    for g in b["groups"]:
        C, st, en = P2.build_costs(sites[g], hs, off, cfg)
        inst.append((C, st, en))
    out = dict(seed=seed, site=site, cap=cap, sorties=len(inst), best=b["flight"],
               best_run_s=t_best)
    modes = ("default", "slow") if cap == 30 else ("default",)
    for mode in modes:
        t0 = time.time()
        res = G.solve_many(inst, mode=mode)
        out[f"glns_{mode}"] = float(sum(r[2] for r in res))
        out[f"glns_{mode}_solver_s"] = float(sum(r[3] for r in res))
        out[f"glns_{mode}_wall_s"] = time.time() - t0
    return out


def gaps():
    """GLNS on the 40 Held-Karp instances of experiment B (same instances)."""
    rows = []
    for n in (8, 11, 14, 16):
        for k in range(10):
            rng = np.random.default_rng(500 + 31 * n + k)
            cfg = E.base_cfg()
            sites = rng.uniform(5, 60, (n, 2))
            hs, off = P3.offsets(E.SITES["Chakaria"], E.PAY, cfg)
            C, st, en = P2.build_costs(sites, hs, off, cfg)
            opt = E.held_karp(C, st, en)
            r = dict(n=n, instance=k, optimum_s=round(opt, 3))
            for mode in ("default", "slow"):
                res = G.solve_many([(C, st, en)], mode=mode)[0]
                r[f"gap_GLNS_{mode}"] = round(100 * (res[2] / opt - 1), 3)
            rows.append(r)
            print(r, flush=True)
    return rows


def main(workers=2):
    import csv
    done = {}
    if os.path.exists(CACHE):
        for line in open(CACHE):
            if line.strip():
                r = json.loads(line)
                done[(r["seed"], r["site"], r["cap"])] = r
    todo = [j for j in JOBS if j not in done]
    print(f"{len(done)} saved, {len(todo)} to go", flush=True)
    with mp.Pool(workers) as pool, open(CACHE, "a") as f:
        for r in pool.imap_unordered(task, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[(r["seed"], r["site"], r["cap"])] = r
            print(f"  {len(done)}/{len(JOBS)}  {r['site']} tank {r['cap']} field {r['seed']}: "
                  f"BEST {r['best']:.0f} s, GLNS {r['glns_default']:.0f} s", flush=True)
    rows = [done[j] for j in JOBS]
    with open("exp_glns_fields.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                      if k in rows[0] else 99)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    g = gaps()
    with open("exp_glns_gaps.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(g[0]))
        w.writeheader()
        w.writerows(g)
    summary()


def summary():
    from scipy import stats
    rows = [json.loads(l) for l in open(CACHE) if l.strip()]
    for site in E.SITES:
        for cap in (30, 100):
            rs = [r for r in rows if r["site"] == site and r["cap"] == cap]
            if not rs:
                continue
            for mode in ("default", "slow"):
                k = f"glns_{mode}"
                if k not in rs[0]:
                    continue
                d = np.array([100 * (r[k] / r["best"] - 1) for r in rs])
                p = stats.wilcoxon([r[k] for r in rs], [r["best"] for r in rs]).pvalue
                print(f"{site:12s} tank {cap:3d} GLNS {mode:7s}: {d.mean():5.2f}% longer than BEST "
                      f"(min {d.min():.2f}, max {d.max():.2f}; BEST better on "
                      f"{int((d > 0).sum())}/{len(d)}; Wilcoxon p {p:.1e}); "
                      f"GLNS solver {np.mean([r[k + '_solver_s'] for r in rs]):.0f} s/field, "
                      f"BEST {np.mean([r['best_run_s'] for r in rs]):.0f} s/field")


if __name__ == "__main__":
    main()
