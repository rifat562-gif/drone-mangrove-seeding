"""Plan routes for the PX4 test and save them: fixed 5 m/s, chosen speed (3 m run-in), chosen speed (0.6 s run-in), stop-and-drop (same search)."""
import sys, pickle, numpy as np
sys.path.insert(0, ".."); sys.path.insert(0, ".")
import speed_test as s, experiments as E, seeding_sim as S, planner_v2 as P2, pg
def hitp(u):
    p = {}
    for v in (0.0, .4, .7, 1.0):
        S.STRATEGIES["x"] = dict(h=5., cruise=5., v_rel=v*5, comp=True, stop=v == 0)
        p[v] = S.hit_probability("x", u, E.PAY["mass"], E.base_cfg(n_drops=40000), np.random.default_rng(1))[0]
    return p
def plan(site, seed, cap, name, tl):
    cfg = E.base_cfg(); u = E.SITES[site]; sites = E.field(seed); lam = 12.5 if cap == 30 else 6.4; p = hitp(u)
    sp = [1.0] if name == "FIX5" else [1.0, .7, .4]; mode = "0.6s" if name == "VAR06" else "3m"
    c2 = dict(cfg, ball_density=E.PAY["density"])
    if name == "STOP":
        off = S.fall_offsets(5.0, 0.0, np.zeros(1), np.zeros(1), u, np.zeros((1, 2)), mass=E.PAY["mass"], cfg=c2)[0]
        P = np.vstack([np.zeros(2), sites - off]); T = s.RR(np.linalg.norm(P[:, None] - P[None], axis=2)); h = cfg["hover_settle"] + .3
        a = ((T[1:, 1:] + h)[:, :, None, None], (T[0, 1:] + h)[:, None], T[1:, 0][:, None])
    else: a = s.costs(sites, u, cfg, sp, 0, mode, p, lam)
    inst = pg.Inst(sites, *a, cap, cfg["battery_s"], cfg["turnaround_s"])
    st = min(pg.initial_solutions(inst).values(), key=lambda q: q[0])[1]
    obj, br, _, it = pg.ils(inst, st, tl, seed=1, temp0=2.0); out = []
    for q in br:
        hd = np.zeros(len(q), np.int32); t = pg.lib.route_heads(np.asarray(q, np.int32), len(q), hd); tg = sites[q]
        if name == "STOP": out.append(dict(targets=tg, P=tg - off, model_t=t)); continue
        v = np.array(sp)[hd//12]; al = s.HS[hd % 12]; un = np.stack([np.cos(al), np.sin(al)], 1); R = np.empty((len(q), 2))
        for i in range(len(q)):
            R[i] = tg[i] - S.fall_offsets(5.0, v[i]*5, al[i:i+1], np.zeros(1), u, np.zeros((1, 2)), mass=E.PAY["mass"], cfg=c2)[0]
        ap = np.full(len(q), 3.0) if mode == "3m" else .6*v*5
        out.append(dict(targets=tg, R=R, A=R - ap[:, None]*un, vel=v[:, None]*5*un, model_t=t - lam*sum(p[0.0] - p[x] for x in v)))
    return out
if __name__ == "__main__":
    f = sys.argv[1]; res = {}
    for site in ("Chakaria", "Nijhum Dwip"):
        for seed in (0, 1):
            for cap in (30, 100):
                for m in ("FIX5", "VAR3", "VAR06", "STOP"):
                    res[site, seed, cap, m] = r = plan(site, seed, cap, m, 60. if m in ("FIX5", "STOP") else 150.)
                    print(site, seed, cap, m, len(r), round(sum(x["model_t"] for x in r)), flush=True); pickle.dump(res, open(f, "wb"))
