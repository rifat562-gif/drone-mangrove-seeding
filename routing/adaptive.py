"""Learning-list algorithm and its controls. Same total search time and same fine-tuning in every variant.
 once    : rough list of 36, one long search, fine-tune (what we have now)
 fine120 : all 120 options in one long search, fine-tune
 random  : repeat: keep the incumbent option, 35 new random ones (idea of Bhat et al. 2025), search, fine-tune
 guided  : repeat: 9 options around each seed's fine-tuned velocity + rough background, search, fine-tune"""
import sys, json, time, numpy as np, fine as Fn, polish as P, replay as Rp, pg3 as pg, experiments as E, speed_test as s
COARSE = np.array([sp*24 + 2*h for sp in (0, 2, 3) for h in range(12)])
_f = {}
def snap(u): return np.argmin(((np.asarray(u)[:, None]/5 - Fn.ALLV[None])**2).sum(2), 1)
def around(i): sp, h = divmod(int(i), 24); return [min(max(sp+a, 0), 4)*24 + (h+b) % 24 for a in (-1, 0, 1) for b in (-1, 0, 1)]
def lists(mode, U, n, rng, D=36):
    if mode in ("once", "first"): return np.tile(COARSE, (n, 1))
    if mode == "fine120": return np.tile(np.arange(120), (n, 1))
    out = np.empty((n, D), int); sn = snap(U)
    for i in range(n):
        L = list(dict.fromkeys(around(sn[i]))) if mode == "guided" else [sn[i]]; pool = [x for x in (COARSE if mode == "guided" else range(120)) if x not in L]
        out[i] = L + list(rng.choice(pool, D - len(L), replace=False))
    return out
def tune(X, routes, U0, ft, lam, p0, cache, u10):
    tot = 0; U = np.array(U0); T = H = 0
    for q in routes:
        k = tuple(q)
        if k not in cache:
            g = P.solve_sortie(X[q], U0[q], ft, lam); c = Rp.replay(g, X[q], u10); ok = c["amax"] < 3.003 and c["vmax"] < 5.005 and c["miss"] < .02 and c["home"] < .02 and c["vend"] < .02
            cache[k] = (g["T"] if ok else 1e6, g["hits"], g["U"])
        t, h, u = cache[k]; T += t; H += h; U[q] = u; tot += t + lam*(len(q)*p0 - h) + 180
    return tot, U, T, H
def run(site, cap, seed, mode, total=60., iters=4, log=False):
    u = E.SITES[site]; X = E.field(seed); lam = 12.5 if cap == 30 else 6.4; rng = np.random.default_rng(seed)
    if site not in _f: _f[site] = P.fit(u)
    ft = _f[site]; off, add, p0 = Fn.seed_tables(u, lam, ft); n = len(X); K = 1 if mode in ("once", "fine120") else iters; best = None; cache = {}; tr = []; t0 = time.time()
    for it in range(K):
        pose = lists(mode if (it or K == 1) else "first", None if best is None else best[2], n, rng); I = pg.Inst(X, *Fn.build(X, pose, off, add), cap, 900., 180.)
        st = min(pg.initial_solutions(I).values(), key=lambda q: q[0])[1] if best is None else best[1]
        o, b, _, _ = pg.ils(I, st, total/K, seed=seed*10+it, temp0=2.0 if it == 0 else 1.0); b = [list(map(int, q)) for q in b]; U0 = np.zeros((n, 2))
        for q in b: h = np.zeros(len(q), np.int32); pg.lib.route_heads(np.asarray(q, np.int32), len(q), h); U0[q] = 5*Fn.ALLV[pose[q, h]]
        del I; v, U, T, H = tune(X, b, U0, ft, lam, p0, cache, u); tr.append((round(o, 1), round(v, 1)))
        if best is None or v < best[0] - 1e-6: best = (v, b, U, T, H)
    return dict(site=site, cap=cap, seed=seed, mode=mode, obj=best[0], f=best[3], hits=best[4], k=len(best[1]), ph=3600*best[4]/(best[3] + 180*len(best[1])), trace=tr, sec=time.time()-t0)
if __name__ == "__main__":
    modes = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]; caps = [int(x) for x in sys.argv[3].split(",")]; tot = float(sys.argv[4]); it = int(sys.argv[5]); out = sys.argv[6]
    for sd in seeds:
        for site in E.SITES:
            for cap in caps:
                for m in modes:
                    r = run(site, cap, sd, m, tot, it); open(out, "a").write(json.dumps(r) + "\n"); print(site, cap, sd, m, "seeds/h %.1f flight %.0f"%(r["ph"], r["f"]), r["trace"], round(r["sec"]), "s", flush=True)
