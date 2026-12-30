"""Learning list on the rival's benchmark (Tsiligirides Set 2, V=3, a=1.5). Every round: exact subset search on the current lists,
then continuous fine-tuning of promising routes. Lists come from fine-tuned velocities (guided) or at random (random)."""
import sys, glob, time, json, ctypes as ct, numpy as np, casadi as ca, fine as Fn, leg_test2 as LT
V, a = 3., 1.5; LL = V*V/a; Tu = V/a; N = 16
rows = [[float(x) for x in l.split()] for l in open(sorted(glob.glob("./hazardous-orienteering-problem/data/op-tsiligirides/set-2/*"))[0]) if len(l.split()) == 3]; P = np.array(rows); ps, pe = P[0, :2], P[1, :2]; X, rw = P[2:, :2], P[2:, 2]; n = len(X); M = 1 << n
op = ct.CDLL("./libop.so"); F = np.ctypeslib.ndpointer(np.float32, flags="C"); op.op.argtypes = [ct.c_int, ct.c_int, F, F, F, F, F]
SL = LT.L; SL.leg_time.restype = ct.c_double; dd = LT.d; SL.leg_time.argtypes = [dd, dd, dd, ct.c_double]; SL.accel.argtypes = [ct.c_double, dd, dd, dd, dd]
R = np.zeros(M); 
for i in range(n): R += rw[i]*((np.arange(M) >> i) & 1)
COARSE = np.array([sp*24 + 2*h for sp in (0, 2, 3) for h in range(12)]); D = 36; f = np.empty(M*n*D, np.float32); best = np.empty(M, np.float32)
def guess(d, v0, v1):
    d, v0, v1 = (np.ascontiguousarray(z, np.float64) for z in (d/LL, v0/V*.9999, v1/V*.9999)); T = SL.leg_time(d, v0, v1, 1e-3)*1.002 + 1e-3; A = np.zeros(2*N); SL.accel(T, d, v0, v1, A); return T*Tu, A.reshape(N, 2)*a
FREE0 = FREE1 = False
LAST = {}
def tune(seq, U0):
    q = [X[j] for j in seq]; m = len(q); o = ca.Opti(); U = o.variable(2, m); o.set_initial(U, U0.T); pts = [ps] + q + [pe]; vel = [(.8*V*(q[0]-ps)/max(np.hypot(*(q[0]-ps)),1e-6) if FREE0 else np.zeros(2))] + list(U0) + [(.8*V*(pe-q[-1])/max(np.hypot(*(pe-q[-1])),1e-6) if FREE1 else np.zeros(2))]; tot = 0; KP = []
    for k in range(m+1):
        d = pts[k+1] - pts[k]; T0, A0 = guess(d, vel[k], vel[k+1]); t = o.variable(); A = o.variable(2, N); W = o.variable(2, N+1); h = t/N
        o.set_initial(t, T0); o.set_initial(A, A0.T); o.set_initial(W, np.vstack([vel[k], vel[k] + np.cumsum(A0, 0)*T0/N]).T)
        
        if k > 0: o.subject_to(W[:, 0] == U[:, k-1])
        elif not FREE0: o.subject_to(W[:, 0] == ca.DM.zeros(2))
        else: o.subject_to(ca.sumsqr(W[:, 0]) <= V*V)
        if k < m: o.subject_to(W[:, N] == U[:, k])
        elif not FREE1: o.subject_to(W[:, N] == ca.DM.zeros(2))
        o.subject_to(W[:, 1:] == W[:, :-1] + h*A); o.subject_to(h*ca.sum2(W[:, :-1]) + .5*h*h*ca.sum2(A) == ca.DM(d))
        o.subject_to(ca.sum1(A**2).T <= a*a); o.subject_to(ca.sum1(W[:, 1:]**2).T <= V*V); o.subject_to(t >= .02); tot += t; KP.append((t, A, W))
    o.minimize(tot); o.solver("ipopt", dict(print_time=False), dict(print_level=0, sb="yes", max_iter=200, tol=1e-6))
    try: s = o.solve(); LAST[tuple(seq)] = [(float(s.value(t)), np.array(s.value(A)).T, np.array(s.value(W[:, 0])).ravel()) for t, A, W in KP]; return float(s.value(tot)), np.array(s.value(U)).reshape(2, m).T
    except Exception: return 1e9, U0
def dp(pose):
    C, st, en = Fn.build(X, pose, np.zeros((120, 2)), np.zeros(120), V, a, 0., ps, pe)
    if FREE0:      # crossing start and finish at any velocity: cheapest over 36 lattice velocities there
        Y = np.vstack([X, ps, pe]); C2 = Fn.build(Y, np.vstack([pose, COARSE, COARSE]), np.zeros((120, 2)), np.zeros(120), V, a, 0., ps, pe)[0]; st = np.ascontiguousarray(C2[n, :n].min(1)); en = np.ascontiguousarray(C2[:n, n+1].min(2)); del C2
    best[:] = 1e30; best[0] = 0; op.op(n, D, C, st, en, best, f); G = f.reshape(M, n, D)
    def path(S):
        j, h = np.unravel_index(np.argmin(G[S] + en), (n, D)); out = [(j, h)]
        while S ^ (1 << j): Q = S ^ (1 << j); i, g = np.unravel_index(np.argmin(G[Q] + C[:, j, :, h]), (n, D)); S = Q; j, h = i, g; out.append((j, h))
        out = out[::-1]; return [x for x, _ in out], V*Fn.ALLV[[pose[x, y] for x, y in out]]
    return path
def around(i): sp, h = divmod(int(i), 24); return [min(max(sp+x, 0), 4)*24 + (h+y) % 24 for x in (-1, 0, 1) for y in (-1, 0, 1)]
def solve(Tm, mode, rounds, rng, per=12, lim=120):
    inc = None; t0 = time.time(); tr = []; tuned = {}
    for r in range(rounds):
        pose = np.tile(COARSE, (n, 1))
        if inc is not None:
            sn = {j: int(np.argmin(((u/V - Fn.ALLV)**2).sum(1))) for j, u in zip(inc[2], inc[3])}
            for i in range(n):
                L = ([] if i not in sn else list(dict.fromkeys(around(sn[i]))) if mode == "guided" else [sn[i]]); pool = [x for x in (COARSE if mode == "guided" else range(120)) if x not in L]; pose[i] = L + list(rng.choice(pool, D-len(L), replace=False))
        path = dp(pose); cur = inc[0] if inc else 0; c = np.flatnonzero((best <= Tm*1.25) & (R >= max(cur, R[best <= Tm].max())))
        for lv in sorted(set(R[c]))[:5]:
            q = c[R[c] == lv]; q = q[np.argsort(best[q])][:per]
            for S in q:
                if time.time()-t0 > lim: break
                seq, U0 = path(int(S)); k = tuple(seq)
                if k in tuned and mode != "guided": pass
                t, U = tune(seq, U0); tuned[k] = min(t, tuned.get(k, 9e9))
                if t <= Tm + 1e-4 and (inc is None or (lv, -t) > (inc[0], -inc[1])): inc = (lv, t, seq, U)
        tr.append(inc[0] if inc else 0)
        if time.time()-t0 > lim: break
    return inc[0] if inc else 0, tr, time.time()-t0, inc
if False:
    pub = {10: (115, 135, 150), 15: (215, 270, 295), 20: (345, 355, 355), 25: (395, 400, 430), 30: (430, 450, 450)}
    FREE0 = FREE1 = True
    for Tm in [int(x) for x in sys.argv[1].split(",")]:
        for mode in ("guided", "random"):
            r = solve(Tm, mode, 12, np.random.default_rng(0)); print("Tmax", Tm, "published quick %d exact %d |"%pub[Tm][1:], mode, "%d"%r[0], [int(x) for x in r[1]], round(r[2]), "s", flush=True)
