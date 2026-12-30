"""Does choosing the release speed per seed (5 / 3.5 / 2 m/s, or a hover) help? Same search, same coarse tables."""
import sys, json, time, numpy as np
sys.path.insert(0, ".."); sys.path.insert(0, ".")
import experiments as E, planner_v2 as P2, planner_v3 as P3, seeding_sim as S, pmm, pg
z = np.load("speed_tables.npz"); V, a = 5.0, 3.0; HS = np.arange(12) * 2*np.pi/12; U = P2.unit(HS)
class Tab(pmm.Cost):
    def __init__(s):
        s.L, s.Tu = V*V/a, V/a; s.r, s.phi = z["r"], z["phi"]; s.rmax = s.r[-1]
        s.t = {k: z[k] for k in z.files}
    def move(s, v0, v1, d, h0, k):
        """speed v0 along h0 -> speed v1 along h0 + 30k deg, displacement d (m)"""
        if v0 < v1:                                  # time reversal: start (v1, h1+pi), end (v0, h0+pi), displacement -d
            return s.move(v1, v0, -d, h0 + 2*np.pi*k/12 + np.pi, (-k) % 12)
        r, ph = s._polar(d, h0); k = np.broadcast_to(k, r.shape); kk = np.where(ph < 0, (-k) % 12, k)
        return s._interp(s.t[f"move_{v0}_{v1}"], kk, r, ph) 
    def rest(s, v1, d, h1):
        r, ph = s._polar(d, h1); return s._interp(s.t[f"rest_{v1}"][None], 0, r, ph)
T = Tab(); RR = P2.pmm_cost(E.base_cfg()).rest_to_rest
def costs(sites, u10, cfg, speeds, hover, mode, p, lam):
    """poses: 12 headings per speed, then optionally one hover pose. Arrival cost includes approach and lam*(pmax-p)."""
    n = len(sites); c2 = dict(cfg, ball_density=E.PAY["density"]); P = []
    for v in speeds:
        off = S.fall_offsets(5.0, v*V, HS, np.zeros(12), u10, np.zeros((12, 2)), mass=E.PAY["mass"], cfg=c2)
        R = sites[:, None] - off[None]; ap = 3.0 if mode == "3m" else 0.6*v*V
        P.append((v, R, R - ap*U[None], ap/(v*V) + lam*(p[0.0] - p[v])))
    D = 12*len(speeds) + int(hover); C = np.zeros((n, n, D, D), np.float32); st = np.zeros((n, D), np.float32); en = st.copy()
    kk = (np.arange(12)[None] - np.arange(12)[:, None]) % 12
    for x, (v0, R0, _, _) in enumerate(P):
        st[:, 12*x:12*x+12] = T.rest(v0, P[x][2], np.broadcast_to(HS, (n, 12))) + P[x][3]
        en[:, 12*x:12*x+12] = T.rest(v0, R0, np.broadcast_to(HS + np.pi, (n, 12)))
        for y, (v1, _, A1, add) in enumerate(P):
            for i in range(n):
                d = A1[:, None] - R0[i][None, :, None]
                C[i, :, 12*x:12*x+12, 12*y:12*y+12] = T.move(v0, v1, d, np.broadcast_to(HS[None, :, None], d.shape[:-1]), np.broadcast_to(kk, d.shape[:-1])) + add
    if hover:
        off = S.fall_offsets(5.0, 0.0, np.zeros(1), np.zeros(1), u10, np.zeros((1, 2)), mass=E.PAY["mass"], cfg=c2)[0]
        H = sites - off; hold = cfg["hover_settle"] + 0.3
        C[:, :, -1, -1] = RR(np.linalg.norm(H[:, None] - H[None], axis=2)) + hold
        st[:, -1] = RR(np.linalg.norm(H, axis=1)) + hold; en[:, -1] = RR(np.linalg.norm(H, axis=1))
        for x, (v, R, A, add) in enumerate(P):
            for i in range(n):
                C[i, :, -1, 12*x:12*x+12] = T.rest(v, A - H[i], np.broadcast_to(HS, (n, 12))) + add
                C[i, :, 12*x:12*x+12, -1] = T.rest(v, -(H[:, None] - R[i][None]), np.broadcast_to(HS + np.pi, (n, 12))) + hold
    return C, st, en
if __name__ == "__main__":
    site, cap, tl, s0, s1, mode = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    cfg = E.base_cfg(); u = E.SITES[site]; p = {}
    for v in (0.0, .4, .7, 1.0):
        S.STRATEGIES["x"] = dict(h=5., cruise=5., v_rel=v*V, comp=True, stop=v == 0)
        p[v] = S.hit_probability("x", u, E.PAY["mass"], E.base_cfg(n_drops=40000), np.random.default_rng(1))[0]
    lam = 12.5 if cap == 30 else 6.4
    out = open("speed_test.jsonl", "a")
    for seed in range(s0, s1):
        sites = E.field(seed); rec = dict(site=site, cap=cap, seed=seed, mode=mode, tl=tl); warm = None
        for name, sp, hov in (("fixed5", [1.0], 0), ("three", [1.0, .7, .4], 0), ("three+hover", [1.0, .7, .4], 1)):
            C, st, en = costs(sites, u, cfg, sp, hov, mode, p, lam)
            inst = pg.Inst(sites, C, st, en, cap, cfg["battery_s"], cfg["turnaround_s"])
            sols = pg.initial_solutions(inst); start = min(sols.values(), key=lambda q: q[0])[1]
            if warm: start = min((start, warm), key=inst.objective)      # superset of poses: never worse than fixed speed
            obj, br, _, it = pg.ils(inst, start, tl, seed=1, temp0=2.0); warm = warm or br
            pv = np.array([p[v] for v in sp for _ in range(12)] + [p[0.0]]*hov); hits = 0; use = np.zeros(len(sp)+hov, int); fl = 0
            for q in br:
                h = np.zeros(len(q), np.int32); t = pg.lib.route_heads(np.asarray(q, np.int32), len(q), h)
                hits += pv[h].sum(); fl += t - lam*(p[0.0] - pv[h]).sum()
                for b in h: use[b//12] += 1
            rec[name] = dict(flight=fl, k=len(br), hits=hits, per_h=3600*hits/(fl + 180*len(br)), use=use.tolist(), it=it)
            del C, inst
        b = rec["fixed5"]["per_h"]
        print(site, cap, mode, seed, {k: (round(rec[k]["flight"]), rec[k]["k"], round(rec[k]["per_h"], 1), f"{100*(rec[k]['per_h']/b-1):+.1f}%", rec[k]["use"], rec[k]["it"]) for k in ("fixed5", "three", "three+hover")}, flush=True)
        out.write(json.dumps(rec) + "\n"); out.flush()
