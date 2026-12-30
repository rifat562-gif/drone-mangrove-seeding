"""All 80 fields: fixed 5 m/s, chosen speed (0.6 s run-in), stop-and-drop. Same search code for all three."""
import sys, os, json, time, numpy as np
sys.path.insert(0, ".."); sys.path.insert(0, ".")
import speed_test as s, experiments as E, seeding_sim as S, planner_v2 as P2, planner_v3 as P3, planner_best as PB, pg2 as pg, make_routes as M
OUT = "run80.jsonl"; os.makedirs("claims", exist_ok=True); PH = {k: M.hitp(u) for k, u in E.SITES.items()}
old = {}
for l in open("../exp_A_cache_best.jsonl"): d = json.loads(l); old[d["site"], d["cap"], d["seed"]] = d
def go(sites, a, cap, tl):
    I = pg.Inst(sites, *a, cap, 900., 180.); st = min(pg.initial_solutions(I).values(), key=lambda q: q[0])[1]
    o, b, h, it = pg.ils(I, st, tl, seed=1, temp0=2.0); return I, o, b, h, it
for seed in range(20):
    for site in E.SITES:
        for cap in (30, 100):
            try: os.close(os.open(f"claims/{site}_{cap}_{seed}", os.O_CREAT | os.O_EXCL))
            except FileExistsError: continue
            cfg = E.base_cfg(); u = E.SITES[site]; p = PH[site]; X = E.field(seed); lam = 12.5 if cap == 30 else 6.4; rec = dict(site=site, cap=cap, seed=seed)
            hs, off = P3.offsets(u, E.PAY, cfg); I, o, b, h, it = go(X, PB.field_costs(X, hs, off, cfg), cap, 30.)
            f = I.objective(b) - 180*len(b); rec["fix"] = dict(f=f, k=len(b), hits=300*p[1.0], it=it, routes=b)
            I, o, b, h, it = go(X, s.costs(X, u, cfg, [1., .7, .4], 0, "0.6s", p, lam), cap, 60.); pv = np.repeat([p[1.0], p[.7], p[.4]], 12); hits = f = 0; use = [0, 0, 0]; heads = []; worst = 0
            for q in b:
                hd = np.zeros(len(q), np.int32); t = pg.lib.route_heads(np.asarray(q, np.int32), len(q), hd); t -= lam*(p[0.0] - pv[hd]).sum(); f += t; worst = max(worst, t); hits += pv[hd].sum(); heads.append(hd.tolist())
                for x in hd: use[x//12] += 1
            rec["var"] = dict(f=f, k=len(b), hits=hits, it=it, use=use, routes=b, heads=heads, longest=worst, half=float(h[h[:, 0] <= 30][-1, 1]), end=o); del I
            hold = 1.8; P = np.vstack([np.zeros(2), X]); T = s.RR(np.linalg.norm(P[:, None] - P[None], axis=2))
            I, o, b, h, it = go(X, ((T[1:, 1:] + hold)[:, :, None, None], (T[0, 1:] + hold)[:, None], T[1:, 0][:, None]), cap, 15.)
            rec["stop"] = dict(f=o - 180*len(b), k=len(b), hits=300*p[0.0], it=it, routes=b)
            rec["old"] = dict(f=old[site, cap, seed]["flight"]["BEST"], k=old[site, cap, seed]["sorties"]["BEST"], hits=300*p[1.0])
            for m in ("fix", "var", "stop", "old"): rec[m]["ph"] = 3600*rec[m]["hits"]/(rec[m]["f"] + 180*rec[m]["k"])
            for m in ("fix", "var", "stop"): assert sorted(sum(rec[m]["routes"], [])) == list(range(300)) and max(map(len, rec[m]["routes"])) <= cap
            open(OUT, "a").write(json.dumps(rec) + "\n"); print(site, cap, seed, {m: round(rec[m]["ph"], 1) for m in ("old", "fix", "var", "stop")}, rec["var"]["use"], f"{100*(rec['var']['half']/rec['var']['end']-1):.2f}%", flush=True)
