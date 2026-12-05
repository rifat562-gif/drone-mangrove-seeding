"""
Physically consistent leg times for the planner (point-mass model, PMM).

The drone is a point mass with |acceleration| <= a and |velocity| <= v (PX4 defaults
3 m/s^2 and 5 m/s). A leg goes from one release pose (position, velocity v along the
release heading) to the next approach pose. Its time is the true minimum time of that
two-point boundary problem, found by bisection on T with a convex (SOCP) feasibility
check: for fixed T the dynamics are linear, |a| <= a and |v| <= v are cones, and with
piecewise-constant acceleration the speed limit at the knots holds everywhere between.

Everything is solved once in normalised units (length v^2/a, time v/a, speed 1,
acceleration 1), so one table serves every (a, v). Table axes: distance r and bearing
phi of the end point in the start-heading frame, and the heading change dh (multiples
of 360/D). Beyond the table the time grows as r / v (straight cruise).

    python pmm.py --build      # builds pmm_table.npz (about 20 min on 2 cores)
"""
import os
import sys
import time

import numpy as np

D = 12
N_STEPS = 60
R_GRID = np.concatenate([[0.0, 0.03, 0.06, 0.09], np.arange(0.12, 2.41, 0.06),
                         np.arange(2.52, 4.81, 0.12), np.arange(5.04, 6.01, 0.24),
                         [7.2, 8.4, 10.0]])
PHI_GRID = np.radians(np.concatenate([[0, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 12.5, 15],
                                      np.arange(20, 181, 5)]))
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pmm_table.npz")


class Feasibility:
    """SOCP: is there a trajectory of duration T between two states? (normalised units)"""
    def __init__(self, n=N_STEPS):
        import cvxpy as cp
        self.cp = cp
        h = 1.0 / n                               # time in units of T (tau = t / T)
        X = cp.Variable((n + 1, 2))
        Xd = cp.Variable((n + 1, 2))
        U = cp.Variable((n, 2))                   # d2X/dtau2 = T^2 * acceleration
        self.p_end = cp.Parameter(2)
        self.v0T = cp.Parameter(2)                # T * start velocity
        self.v1T = cp.Parameter(2)                # T * end velocity
        self.T2 = cp.Parameter(nonneg=True)       # T^2 * a_max
        self.Tv = cp.Parameter(nonneg=True)       # T * v_max
        cons = [X[0] == 0, Xd[0] == self.v0T, X[n] == self.p_end, Xd[n] == self.v1T,
                X[1:] == X[:-1] + h * Xd[:-1] + 0.5 * h * h * U,
                Xd[1:] == Xd[:-1] + h * U,
                cp.norm(U, axis=1) <= self.T2,
                cp.norm(Xd, axis=1) <= self.Tv]
        self.prob = cp.Problem(cp.Minimize(0), cons)
        self.X, self.Xd, self.U = X, Xd, U

    def ok(self, T, p_end, v0, v1):
        self.p_end.value = np.asarray(p_end, float)
        self.v0T.value = T * np.asarray(v0, float)
        self.v1T.value = T * np.asarray(v1, float)
        self.T2.value = T * T
        self.Tv.value = T
        try:
            self.prob.solve(solver="CLARABEL", warm_start=True)
        except Exception:
            return False
        return self.prob.status in ("optimal", "optimal_inaccurate")

    def min_time(self, p_end, v0, v1, tol=2e-3):
        """Smallest feasible duration. Feasibility is NOT monotone in T: with the speed
        limit active at both ends, a short leg can be flown quickly (slight speed
        modulation) or only much later (a loop), with a gap of infeasible durations in
        between. So instead of plain bisection we scan upward from the lower bound
        (finely near it, then geometrically), stop at the first feasible duration and
        bisect only inside that last bracket."""
        p_end, v0, v1 = (np.asarray(a, float) for a in (p_end, v0, v1))
        lo = max(np.linalg.norm(p_end), np.linalg.norm(v1 - v0))
        if lo < 1e-9 or self.ok(lo * (1 + 1e-6) + 1e-9, p_end, v0, v1):
            return lo
        s = p_end - 0.5 * v1 - 0.5 * v0               # feasible stop-and-go upper bound
        d = np.linalg.norm(s)
        hi = np.linalg.norm(v0) + np.linalg.norm(v1) + (d + 1 if d >= 1 else 2 * np.sqrt(d))
        hi = max(hi * 1.05 + 0.05, lo + 0.05)
        grid = list(lo * np.array([1.001, 1.003, 1.01, 1.03, 1.06, 1.1, 1.15, 1.2, 1.3, 1.45]))
        t = max(lo * 1.6, 0.3)
        while t < hi:
            grid.append(t)
            t *= 1.12
        grid.append(hi)
        prev = lo
        for T in grid:
            if T <= prev:
                continue
            if self.ok(T, p_end, v0, v1):
                lo_b, hi_b = prev, T
                break
            prev = T
        else:
            hi_b = hi
            while not self.ok(hi_b, p_end, v0, v1):
                hi_b *= 1.5
                if hi_b > 1e4:
                    return np.nan
            lo_b = prev
        while hi_b - lo_b > tol * max(1.0, lo_b):
            mid = 0.5 * (lo_b + hi_b)
            if self.ok(mid, p_end, v0, v1):
                hi_b = mid
            else:
                lo_b = mid
        return hi_b

    def trajectory(self, T, p_end, v0, v1):
        """Solve at duration T and return (t, p, v, a) on the knots (normalised units)."""
        assert self.ok(T, p_end, v0, v1)
        n = self.U.shape[0]
        t = np.linspace(0, T, n + 1)
        return t, self.X.value.copy(), self.Xd.value / T, self.U.value / (T * T)


_F = None


def _cell(args):
    global _F
    if _F is None:
        _F = Feasibility()
    kind, r, phi, k = args
    p = r * np.array([np.cos(phi), np.sin(phi)])
    if kind == "move":
        dh = 2 * np.pi * k / D
        return _F.min_time(p, [1.0, 0.0], [np.cos(dh), np.sin(dh)])
    return _F.min_time(p, [0.0, 0.0], [1.0, 0.0])        # from rest


def build(workers=2):
    import multiprocessing as mp
    jobs = [("move", r, ph, k) for k in range(D) for r in R_GRID for ph in PHI_GRID]
    jobs += [("rest", r, ph, 0) for r in R_GRID for ph in PHI_GRID]
    t0 = time.time()
    with mp.Pool(workers) as pool:
        out = []
        for i, v in enumerate(pool.imap(_cell, jobs, chunksize=45), 1):
            out.append(v)
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)} cells, {time.time() - t0:.0f} s", flush=True)
    out = np.array(out)
    nm = D * len(R_GRID) * len(PHI_GRID)
    move = out[:nm].reshape(D, len(R_GRID), len(PHI_GRID))
    rest = out[nm:].reshape(len(R_GRID), len(PHI_GRID))
    np.savez_compressed(TABLE, move=move, rest=rest, r=R_GRID, phi=PHI_GRID, D=D)
    print(f"table saved ({time.time() - t0:.0f} s), NaN cells: {np.isnan(out).sum()}")


# ------------------------------------------------------------------ lookup
class Cost:
    """Leg times in seconds for given a (m/s^2) and v (m/s), from the normalised table
    (bilinear in r and |phi|, exact in the heading change; straight cruise beyond)."""
    def __init__(self, a, v, path=TABLE):
        z = np.load(path)
        self.a, self.v = a, v
        self.L, self.Tu = v * v / a, v / a           # length and time units
        self.r, self.phi = z["r"], z["phi"]
        self.rmax = self.r[-1]
        self.move = z["move"]                        # (D, nr, nphi)
        self.rest = z["rest"][None]                  # (1, nr, nphi)

    def _polar(self, d, ang0):
        """d: (..., 2) metres in the world frame, ang0: heading defining the frame."""
        c, s = np.cos(ang0), np.sin(ang0)
        x = (c * d[..., 0] + s * d[..., 1]) / self.L
        y = (-s * d[..., 0] + c * d[..., 1]) / self.L
        return np.hypot(x, y), np.arctan2(y, x)

    def _interp(self, tab, k, r, phi):
        """Bilinear in (r, |phi|), except in cells that straddle a jump of the minimum-time
        function (the speed limit is active at both ends, so T is discontinuous in places):
        there the largest corner is used, so the planner can never exploit an
        interpolated short cut that does not exist."""
        rc = np.minimum(r, self.rmax)
        ir = np.clip(np.searchsorted(self.r, rc, side="right") - 1, 0, len(self.r) - 2)
        dr = self.r[ir + 1] - self.r[ir]
        wr = (rc - self.r[ir]) / dr
        ap = np.abs(phi)
        ip = np.clip(np.searchsorted(self.phi, ap, side="right") - 1, 0, len(self.phi) - 2)
        dp = self.phi[ip + 1] - self.phi[ip]
        wp = (ap - self.phi[ip]) / dp
        c00, c10 = tab[k, ir, ip], tab[k, ir + 1, ip]
        c01, c11 = tab[k, ir, ip + 1], tab[k, ir + 1, ip + 1]
        t = c00 * (1 - wr) * (1 - wp) + c10 * wr * (1 - wp) + c01 * (1 - wr) * wp + c11 * wr * wp
        cmax = np.maximum(np.maximum(c00, c10), np.maximum(c01, c11))
        cmin = np.minimum(np.minimum(c00, c10), np.minimum(c01, c11))
        smooth = 0.15 + 1.2 * (dr + self.r[ir + 1] * dp)   # largest change a smooth cell has
        t = np.where(cmax - cmin > smooth, cmax, t)
        t = np.where(r < 1e-6, tab[k, 0, 0], t)            # zero-length leg: bearing undefined
        return (t + np.maximum(r - self.rmax, 0.0)) * self.Tu

    def move_time(self, d, h0, k):
        """From velocity v along h0 to velocity v along h0 + 2 pi k / D, displacement d."""
        r, phi = self._polar(d, h0)
        k = np.broadcast_to(np.asarray(k), r.shape)
        kk = np.where(phi < 0, (-k) % D, k)          # mirror image
        return self._interp(self.move, kk, r, phi)

    def from_rest_time(self, d, h1):
        """From rest to velocity v along h1, displacement d (table is in the end frame)."""
        r, phi = self._polar(d, h1)
        return self._interp(self.rest, 0, r, phi)

    def to_rest_time(self, d, h0):
        """From velocity v along h0 to rest, displacement d: time reversal of a from-rest
        leg that ends with velocity along h0 + pi after displacement -d."""
        return self.from_rest_time(-d, h0 + np.pi)

    def rest_to_rest(self, dist):
        x = np.asarray(dist) / self.L
        return np.where(x >= 1, x + 1, 2 * np.sqrt(np.maximum(x, 0))) * self.Tu


def check(n=150, seed=0):
    """Accuracy of the table against direct solves (a = 3, v = 5), and of the 60-step
    discretisation against 200 steps."""
    rng = np.random.default_rng(seed)
    c, F, F2 = Cost(3.0, 5.0), Feasibility(), Feasibility(200)
    rows = []
    for i in range(n):
        far = i % 5 == 4
        r = rng.uniform(60, 200) if far else rng.uniform(0, 40)
        b = rng.uniform(-np.pi, np.pi)
        d = r * np.array([np.cos(b), np.sin(b)])
        h0 = 2 * np.pi * rng.integers(D) / D
        k = int(rng.integers(D))
        kind = "rest" if i % 3 == 2 else "move"
        if kind == "move":
            u0 = np.array([np.cos(h0), np.sin(h0)])
            u1 = np.array([np.cos(h0 + 2 * np.pi * k / D), np.sin(h0 + 2 * np.pi * k / D)])
            tab = float(c.move_time(d[None], np.array([h0]), np.array([k]))[0])
        else:
            u0 = np.zeros(2)
            u1 = np.array([np.cos(h0), np.sin(h0)])
            tab = float(c.from_rest_time(d[None], np.array([h0]))[0])
        ex = F.min_time(d / c.L, u0, u1) * c.Tu
        ex2 = F2.min_time(d / c.L, u0, u1) * c.Tu if i < 30 else np.nan
        rows.append((kind, far, r, tab, ex, ex2))
    a = np.array([(x[2], x[3], x[4], x[5], x[1]) for x in rows], float)
    err = a[:, 1] - a[:, 2]
    near, far = a[:, 4] == 0, a[:, 4] == 1
    print(f"table vs direct, legs <= 40 m: mean |err| {np.mean(np.abs(err[near])):.3f} s, "
          f"max {np.max(np.abs(err[near])):.3f} s, mean leg {np.mean(a[near, 2]):.2f} s")
    print(f"table vs direct, legs 60-200 m: mean |err| {np.mean(np.abs(err[far])):.3f} s, "
          f"max {np.max(np.abs(err[far])):.3f} s, mean leg {np.mean(a[far, 2]):.2f} s")
    ok = ~np.isnan(a[:, 3])
    d2 = a[ok, 2] - a[ok, 3]
    print(f"60 vs 200 steps: mean {np.mean(d2):.3f} s, max {np.max(d2):.3f} s (60 steps is "
          f"{'longer' if np.mean(d2) > 0 else 'shorter'}, i.e. slightly conservative)")
    return a


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--build" in sys.argv:
        build(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2)
    else:
        F = Feasibility()
        t0 = time.time()
        for p, v1 in [([2, 0], [1, 0]), ([0.5, 0.5], [0, 1]), ([0.3, 0], [-1, 0]), ([5, 3], [0, -1])]:
            print(p, v1, round(F.min_time(p, [1, 0], v1), 4))
        print("4 legs in", round(time.time() - t0, 2), "s")
