"""Test 1. Fine-tune a planned sortie: every release velocity (speed and direction) becomes free, and the drop point
moves with it: R_i = target_i - off(u_i). Whole sortie solved at once (IPOPT), started from the grid plan.
Legs: piecewise-constant acceleration, N steps, |a| <= 3, |v| <= 5 at the knots -> the result is a flyable path."""
import sys, numpy as np, casadi as ca
sys.path.insert(0, ".."); import pmm, seeding_sim as S, experiments as E, planner_v2 as P2
N = 16; AM, VM = 3.0, 5.0; F = pmm.Feasibility(N); RUN = 0.6
def fit(u10, p_fun=None):
    """polynomial fits of landing offset (vx, vy) and hit probability (|v|^2)"""
    c = dict(E.base_cfg(), ball_density=E.PAY["density"]); g = np.linspace(-5, 5, 21); X, Y = np.meshgrid(g, g); m = np.hypot(X, Y) <= 5.01; x, y = X[m], Y[m]
    o = np.array([S.fall_offsets(5., np.hypot(a, b), np.array([np.arctan2(b, a)]), np.zeros(1), u10, np.zeros((1, 2)), mass=E.PAY["mass"], cfg=c)[0] for a, b in zip(x, y)])
    ex = [(i, j) for i in range(6) for j in range(6 - i)]; A = np.stack([x**i*y**j for i, j in ex], 1); co = np.linalg.lstsq(A, o, rcond=None)[0]
    err = np.abs(A@co - o).max(); vs = np.linspace(0, 5, 11); pr = []
    for v in vs:
        S.STRATEGIES["q"] = dict(h=5., cruise=5., v_rel=float(v), comp=True, stop=v == 0); pr.append(S.hit_probability("q", u10, E.PAY["mass"], E.base_cfg(n_drops=60000), np.random.default_rng(1))[0])
    pc = np.linalg.lstsq(np.stack([vs**0, vs**2, vs**4], 1), np.array(pr), rcond=None)[0]
    return ex, co, pc, err, np.abs(np.stack([vs**0, vs**2, vs**4], 1)@pc - pr).max()
def off_of(fit_, v):
    ex, co = fit_[0], fit_[1]; b = [v[0]**i*v[1]**j for i, j in ex]
    return sum(co[k, 0]*b[k] for k in range(len(ex))), sum(co[k, 1]*b[k] for k in range(len(ex)))
def p_of(fit_, v): s = v[0]**2 + v[1]**2; q = fit_[2]; return q[0] + q[1]*s + q[2]*s*s
def guess(p0, v0, p1, v1):
    L, Tu = VM**2/AM, VM/AM; T = F.min_time((p1-p0)/L, v0/VM, v1/VM)*(1+1e-3)+1e-4; _, X, Vn, An = F.trajectory(T, (p1-p0)/L, v0/VM, v1/VM)
    return T*Tu, Vn*VM, An*AM
def solve_sortie(tg, U0, fit_, lam, free=True, maxit=300, fixspeed=False):
    """returns dict(T flight time, U velocities, hits, ok)"""
    n = len(tg); opt = ca.Opti(); U = opt.variable(2, n) if free else ca.DM(U0.T); obj = 0; z = np.zeros(2)
    offs0 = np.array([[float(q) for q in off_of(fit_, u)] for u in U0]); R0 = tg - offs0; A0 = R0 - RUN*U0
    if free: opt.set_initial(U, U0.T)
    Ts = []; init = []; AA = []; VV = []
    for k in range(n + 1):
        p0n, v0n = (z, z) if k == 0 else (R0[k-1], U0[k-1]); p1n, v1n = (z, z) if k == n else (A0[k], U0[k])
        T_, V_, A_ = guess(p0n, v0n, p1n, v1n); T = opt.variable(); a = opt.variable(2, N); v = opt.variable(2, N+1)
        opt.set_initial(T, T_); opt.set_initial(a, A_.T); opt.set_initial(v, V_.T); h = T/N
        if k == 0: ps, vs = ca.DM.zeros(2), ca.DM.zeros(2)
        else: o = off_of(fit_, (U[0, k-1], U[1, k-1])); ps = ca.DM(tg[k-1]) - ca.vertcat(*o); vs = U[:, k-1]
        if k == n: pe, ve = ca.DM.zeros(2), ca.DM.zeros(2)
        else: o = off_of(fit_, (U[0, k], U[1, k])); pe = ca.DM(tg[k]) - ca.vertcat(*o) - RUN*U[:, k]; ve = U[:, k]
        opt.subject_to(v[:, 0] == vs); opt.subject_to(v[:, N] == ve); opt.subject_to(v[:, 1:] == v[:, :-1] + h*a)
        opt.subject_to(ps + h*ca.sum2(v[:, :-1]) + .5*h*h*ca.sum2(a) == pe)      # displacement
        opt.subject_to(ca.sum1(a**2).T <= AM**2); opt.subject_to(ca.sum1(v[:, 1:N]**2).T <= VM**2); opt.subject_to(T >= 0.05); Ts.append(T); init.append(T_); AA.append(a); VV.append(v)
        obj += T
        if k < n: obj += RUN - lam*p_of(fit_, (U[0, k], U[1, k]))
    if free: opt.subject_to(ca.sum1(U**2).T == VM**2 if fixspeed else ca.sum1(U**2).T <= VM**2)
    opt.minimize(obj); opt.solver("ipopt", dict(print_time=False), dict(print_level=0, max_iter=maxit, tol=1e-5, sb="yes", mu_strategy="adaptive"))
    try: s = opt.solve(); ok = True; g = s.value
    except Exception: ok = False; g = opt.debug.value
    Uo = np.array(g(U)).T.reshape(n, 2) if free else U0
    return dict(T=float(sum(g(t) for t in Ts)) + RUN*n, U=Uo, hits=float(sum(p_of(fit_, u) for u in Uo)), ok=ok, T0=float(sum(init)) + RUN*n, leg=[float(g(t)) for t in Ts], acc=[np.array(g(a)).T for a in AA])
if __name__ == "__main__":
    import json, time
    ft = fit(5.2); print("fit error: offset m", round(ft[3], 4), "hit prob", round(ft[4], 4))
    r = next(x for x in map(json.loads, open("run80.jsonl")) if x["site"] == "Chakaria" and x["cap"] == 30 and x["seed"] == 0); X = E.field(0)
    for q, h in list(zip(r["var"]["routes"], r["var"]["heads"]))[:3]:
        h = np.array(h); sp = np.array([5., 3.5, 2.])[h//12]; a = (h % 12)*2*np.pi/12; U0 = sp[:, None]*np.stack([np.cos(a), np.sin(a)], 1)
        t = time.time(); f = solve_sortie(X[q], U0, ft, 12.5, False); t1 = time.time()-t; t = time.time(); g = solve_sortie(X[q], U0, ft, 12.5)
        print(len(q), "grid T0 %.2f fixed-U NLP %.2f (%s %.0fs) | free %.2f ok %s hits %.2f -> %.2f  %.1fs"%(f["T0"], f["T"], f["ok"], t1, g["T"], g["ok"], sum(float(p_of(ft, u)) for u in U0), g["hits"], time.time()-t), "speeds", np.hypot(*g["U"].T).round(1)[:12], flush=True)
