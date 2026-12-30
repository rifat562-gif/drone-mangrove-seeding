"""Python wrapper and search driver for the pose-aware Split + local search (C core)."""
import ctypes as ct, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import planner_v2 as P2, planner_v3 as P3, planner_best as PB
import elkai

lib = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpgvrp3_half.so"))
F = np.ctypeslib.ndpointer(dtype=np.float32, flags="C")
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C")
lib.set_data.argtypes = [ct.c_int, ct.c_int, np.ctypeslib.ndpointer(dtype=np.float16, flags="C"), F, F]
lib.route_cost.argtypes = [I, ct.c_int]; lib.route_cost.restype = ct.c_double
lib.route_heads.argtypes = [I, ct.c_int, I]; lib.route_heads.restype = ct.c_double
lib.split.argtypes = [I, ct.c_int, ct.c_int, ct.c_double, ct.c_double, I, ct.POINTER(ct.c_int)]
lib.split.restype = ct.c_double
lib.local_search.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_double, I, I, I,
                             ct.c_int, ct.c_int, ct.c_uint]
lib.local_search.restype = ct.c_double


class Inst:
    def __init__(self, sites, C, st, en, cap, battery, turn, K=15):
        self.sites, self.n, self.cap = sites, len(sites), cap
        self.C = np.ascontiguousarray(C, dtype=np.float16)
        self.st = np.ascontiguousarray(st, dtype=np.float32)
        self.en = np.ascontiguousarray(en, dtype=np.float32)
        self.bat, self.turn = float(battery), float(turn)
        lib.set_data(self.n, self.C.shape[2], self.C, self.st, self.en)
        d = np.linalg.norm(sites[:, None] - sites[None], axis=2)
        np.fill_diagonal(d, np.inf)
        self.K = K
        self.nbr = np.ascontiguousarray(np.argsort(d, axis=1)[:, :K], dtype=np.int32)

    def bind(self):
        lib.set_data(self.n, self.C.shape[2], self.C, self.st, self.en)

    def route_cost(self, r):
        return lib.route_cost(np.asarray(r, dtype=np.int32), len(r)) if len(r) else 0.0

    def split(self, giant):
        o = np.asarray(giant, dtype=np.int32)
        cuts = np.zeros(len(o) + 1, dtype=np.int32); ns = ct.c_int(0)
        obj = lib.split(o, len(o), self.cap, self.bat, self.turn, cuts, ct.byref(ns))
        c = list(cuts[:ns.value]) + [len(o)]
        return obj, [list(map(int, o[c[k]:c[k + 1]])) for k in range(ns.value)]

    def objective(self, routes):
        return sum(self.route_cost(r) + self.turn for r in routes if len(r))

    def ls(self, routes, extra=2, passes=50, seed=0):
        R = len(routes) + extra
        rt = np.zeros((R, self.cap), dtype=np.int32); ln = np.zeros(R, dtype=np.int32)
        for k, r in enumerate(routes):
            rt[k, :len(r)] = r; ln[k] = len(r)
        obj = lib.local_search(self.n, R, self.cap, self.bat, self.turn, rt, ln, self.nbr,
                               self.K, passes, seed)
        return obj, [list(map(int, rt[k, :ln[k]])) for k in range(R) if ln[k]]


def giant_from_routes(inst, routes):
    """concatenate sorties ordered by mean angle from the base"""
    ang = [np.arctan2(*inst.sites[r].mean(0)[::-1]) for r in routes]
    return [v for k in np.argsort(ang) for v in routes[k]]


def perturb(giant, rng, k=3, maxlen=8):
    g = list(giant)
    for _ in range(k):
        L = int(rng.integers(1, maxlen + 1)); i = int(rng.integers(0, len(g) - L))
        seg = g[i:i + L]; del g[i:i + L]
        if rng.random() < 0.5: seg = seg[::-1]
        j = int(rng.integers(0, len(g) + 1)); g[j:j] = seg
    return g


def lkh_giant(inst, runs=1):
    Cmin = inst.C.min(axis=(2, 3)).astype(float)
    return PB.lkh_order(Cmin, inst.st.min(1).astype(float), inst.en.min(1).astype(float), runs)


def solve(inst, rng, time_limit=60.0, init_routes=None, log=False):
    t0 = time.time()
    inst.bind()
    if init_routes is None:
        giant = lkh_giant(inst)
        obj, routes = inst.split(giant)
    else:
        routes = [list(r) for r in init_routes]
        obj, routes = inst.split(giant_from_routes(inst, routes))
    obj, routes = inst.ls(routes, seed=int(rng.integers(1 << 30)))
    best, best_r = obj, routes
    cur, cur_r = obj, routes
    it = 0
    hist = [(time.time() - t0, best)]
    while time.time() - t0 < time_limit:
        it += 1
        g = perturb(giant_from_routes(inst, cur_r), rng, k=int(rng.integers(2, 6)))
        o2, r2 = inst.split(g)
        o2, r2 = inst.ls(r2, seed=int(rng.integers(1 << 30)))
        if o2 < cur - 1e-6 or rng.random() < 0.02:
            cur, cur_r = o2, r2
        if o2 < best - 1e-6:
            best, best_r = o2, r2
            hist.append((time.time() - t0, best))
            if log: print(f"  it {it} t={time.time()-t0:.1f}s best {best:.2f}", flush=True)
        if it % 200 == 0:
            cur, cur_r = best, best_r
    return best, best_r, it, hist


lib.ils.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_double, I, I, I, ct.c_int,
                    np.ctypeslib.ndpointer(dtype=np.float64, flags="C"), ct.c_double, ct.c_uint,
                    ct.c_int, ct.c_int, ct.c_double, np.ctypeslib.ndpointer(dtype=np.float64, flags="C"),
                    ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_long)]
lib.ils.restype = ct.c_double


def ils(inst, routes, time_limit, seed=0, rmin=5, rmax=15, temp0=5.0, extra=2):
    inst.bind()
    R = len(routes) + extra
    rt = np.zeros((R, inst.cap), dtype=np.int32); ln = np.zeros(R, dtype=np.int32)
    for k, r in enumerate(routes):
        rt[k, :len(r)] = r; ln[k] = len(r)
    xy = np.ascontiguousarray(inst.sites, dtype=np.float64)
    hist = np.zeros(2 * 4000); nh = ct.c_int(0); it = ct.c_long(0)
    obj = lib.ils(inst.n, R, inst.cap, inst.bat, inst.turn, rt, ln, inst.nbr, inst.K, xy,
                  time_limit, seed, rmin, rmax, temp0, hist, 4000, ct.byref(nh), ct.byref(it))
    return obj, [list(map(int, rt[k, :ln[k]])) for k in range(R) if ln[k]], \
        hist[:2 * nh.value].reshape(-1, 2), it.value


def lkh_route(inst, g):
    """order one sortie with LKH on min-over-headings costs, then exact headings later"""
    if len(g) <= 2: return list(g)
    gi = np.array(g)
    Cm = inst.C[np.ix_(gi, gi)].min(axis=(2, 3)).astype(float)
    o = PB.lkh_order(Cm, inst.st[gi].min(1).astype(float), inst.en[gi].min(1).astype(float), 1)
    return [g[k] for k in o]


def initial_solutions(inst):
    """candidate starts: pose-aware split of an LKH giant tour, plus wedge and nearest-neighbour
    partitions routed by LKH; each improved by local search"""
    inst.bind()
    cands = {}
    cands["split"] = inst.split(lkh_giant(inst))[1]
    for name, groups in PB.candidate_partitions(inst.sites, inst.cap).items():
        cands[name] = [lkh_route(inst, g) for g in groups]
    out = {}
    for name, routes in cands.items():
        out[name] = inst.ls(routes)
    return out
