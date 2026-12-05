"""
Check the planner in PX4 SITL: fly every sortie of whole fields with the real PX4 flight
stack (SIH quadcopter, default PX4 limits 5 m/s and 3 m/s^2, constant wind), then compare

  1. flight time measured in SITL with the time our model predicted, per method;
  2. where the seeds would land: at each site the release is triggered at the moment
     the predicted landing point (drone position + seed-fall offset for the drone's
     ACTUAL velocity, latency compensated) comes closest to the target. The leftover
     miss is added to the same noise as the model (GNSS error, gusts, wind estimate,
     timing jitter) to get a hit rate.

Methods: BEST (planner_best), OURS (old ALNS planner), FLY-NN (in-flight release,
no planning), STOP-IDEAL (stop over each site, 1.8 s hold).

Usage (PX4 must be running, see sitl_fly.py):
    python sitl_validate.py --pilot            # pick the waypoint acceptance radius
    python sitl_validate.py --fields 0 1 2     # fly; results cached in sitl_cache.jsonl
    python sitl_validate.py --analyse          # tables and figure from the cache
"""
import json
import os
import sys
import time

import numpy as np

import experiments as E
import planner_v2 as P2
import planner_v3 as P3
import seeding_sim as S

L = P2.L_APPROACH
HOLD = 1.8                 # s, hover settle 1.5 + servo 0.3 (STOP-IDEAL)
CACHE = "sitl_cache.jsonl"
LOGDIR = "sitl_logs"
METHODS = ["BEST", "OURS", "FLY-NN", "STOP-IDEAL"]


# ------------------------------------------------------------------ routes
def routes(site, seed, cap):
    """Same planning calls, in the same random order, as experiments.task_A."""
    import planner_best as PB
    u10 = E.SITES[site]
    rng = np.random.default_rng(seed * 7 + cap)
    cfg = E.base_cfg(capacity=cap)
    sites = E.field(seed)
    hs, off = P3.offsets(u10, E.PAY, cfg)
    U = P2.unit(hs)
    groups = P2.sorties_nn(sites, cap)
    out = {m: [] for m in METHODS}

    def fly_sortie(idx, heads, t_model):
        tg = sites[idx]
        R = tg - off[heads]
        A = R - L * U[heads]
        return dict(targets=tg.tolist(), heads=[int(h) for h in heads], model_t=float(t_model),
                    R=R.tolist(), A=A.tolist())

    for g in groups:
        tg = sites[g]
        C, st, en = P2.build_costs(tg, hs, off, cfg)
        order = list(range(len(g)))
        h_nn = P2.travel_headings(order, tg)
        out["FLY-NN"].append(fly_sortie(np.array(g), np.array(h_nn),
                                        P2.tour_time(order, h_nn, C, st, en)))
        o = P2.alns(order, tg, C, st, en, rng, iters=E.ALNS_ITERS)[0]
        t, h = P2.dp_headings(o, C, st, en)
        out["OURS"].append(fly_sortie(np.array(g)[o], np.array(h), t))
    # STOP-IDEAL: its own planned sorties (experiments.stop_ideal), hover over the
    # drift-compensated drop point of each target
    drift = S.fall_offsets(5.0, 0.0, np.zeros(1), np.zeros(1), u10, np.zeros((1, 2)),
                           mass=E.PAY["mass"], cfg=dict(cfg, ball_density=E.PAY["density"]))[0]
    for g in E.stop_ideal(sites, cap, cfg)[1]:
        tg = sites[g]
        t = E.stop_flight([list(range(len(tg)))], tg, None, cfg)
        out["STOP-IDEAL"].append(dict(targets=tg.tolist(), model_t=float(t), P=(tg - drift).tolist()))
    b = PB.best_plan(sites, cap, hs, off, cfg, rng)
    for idx, heads, t in b["plans"]:
        out["BEST"].append(fly_sortie(np.array(idx), np.array(heads), t))
    return out


def waypoints(sortie, acc):
    if "P" in sortie:                                    # stop-and-drop
        return [(p[0], p[1], HOLD, acc) for p in sortie["P"]]
    pts = []
    for a, r in zip(sortie["A"], sortie["R"]):
        pts += [(a[0], a[1], 0, acc), (r[0], r[1], 0, acc)]
    return pts


# ------------------------------------------------------------------ release analysis
class OffsetTable:
    """Seed-fall offset as a function of release height, ground speed and heading."""
    def __init__(self, u10, cfg):
        from scipy.interpolate import RegularGridInterpolator
        self.h = np.linspace(4.0, 6.0, 9)
        self.v = np.linspace(0.0, 7.0, 29)
        self.a = np.linspace(0.0, 2 * np.pi, 73)
        H, V, A = np.meshgrid(self.h, self.v, self.a, indexing="ij")
        c = dict(cfg, ball_density=E.PAY["density"])
        off = np.empty(H.shape + (2,))
        for i, h in enumerate(self.h):                   # fall_offsets takes one height
            n = V[i].size
            off[i] = S.fall_offsets(h, V[i].ravel(), A[i].ravel(), np.zeros(n), u10,
                                    np.zeros((n, 2)), mass=E.PAY["mass"], cfg=c
                                    ).reshape(V[i].shape + (2,))
        self.f = [RegularGridInterpolator((self.h, self.v, self.a), off[..., k]) for k in range(2)]

    def __call__(self, h, vx, vy):
        sp = np.clip(np.hypot(vx, vy), 0, 7.0)
        ang = np.mod(np.arctan2(vy, vx), 2 * np.pi)
        pts = np.stack([np.clip(h, 4.0, 6.0), sp, ang], axis=-1)
        return np.stack([self.f[0](pts), self.f[1](pts)], axis=-1)


def noise_samples(strategy, u10, cfg, rng, n=20000):
    """Same error terms as seeding_sim.hit_probability, returned as samples (n, 2)."""
    s = S.STRATEGIES[strategy]
    c = dict(cfg, ball_density=E.PAY["density"])
    heading = rng.uniform(0, 2 * np.pi, n)
    wd = np.zeros(n)
    v = s["v_rel"]
    sig = c["turb_intensity"] * S.wind_at(s["h"] / 2, u10, c["z0"])
    actual = S.fall_offsets(s["h"], v, heading, wd, u10, rng.normal(0, 1, (n, 2)) * sig,
                            mass=E.PAY["mass"], cfg=c)
    pred = S.fall_offsets(s["h"], v, heading, wd, u10, rng.normal(0, c["wind_est_std"], (n, 2)),
                          mass=E.PAY["mass"], cfg=c)
    err = actual - pred + rng.normal(0, c["pos_std"], (n, 2))
    if v > 0:
        j = rng.normal(0, c["release_jitter"], n) * v
        err += np.stack([j * np.cos(heading), j * np.sin(heading)], axis=1)
    return err


def releases(log, sortie, table, lat):
    """Best release moment at each site and the leftover (deterministic) miss vector."""
    t, x, y, z = log["t"], log["x"], log["y"], log["z"]
    vx, vy = log["vx"], log["vy"]
    # latency compensated trigger: the seed leaves `lat` s after the command, so the
    # command is sent when (state propagated by lat) gives a landing point on target.
    # Equivalent: choose the actual leaving moment directly.
    land = np.stack([x, y], axis=1) + table(z, vx, vy)
    out = []
    reached = {int(k): v for k, v in log["reached"].items()}
    n = len(sortie["targets"])
    stop = "P" in sortie
    for k, tgt in enumerate(sortie["targets"]):
        if stop:
            lo_seq, hi_seq = k, k + 2                   # previous site .. next site
        else:
            lo_seq, hi_seq = 2 * k, 2 * k + 3          # previous R .. next A
        t_lo = reached.get(lo_seq, t[0])
        t_hi = reached.get(min(hi_seq, (n if stop else 2 * n) + 1), t[-1])
        w = (t >= t_lo - 0.5) & (t <= t_hi + 0.5)
        if w.sum() < 2:
            w = np.ones_like(t, dtype=bool)
        d = np.linalg.norm(land[w] - np.array(tgt), axis=1)
        i = np.flatnonzero(w)[int(np.argmin(d))]
        out.append(dict(miss=(land[i] - np.array(tgt)).tolist(), speed=float(np.hypot(vx[i], vy[i])),
                        z=float(z[i])))
    return out


def flight_time(log, seq_end, alt=5.0):
    """Sim time from end of take-off to arrival back over home. Uses PX4's 'item reached'
    messages; if one was lost, falls back to the altitude trace."""
    t, z = log["t"], log["z"]
    up = np.flatnonzero(z >= alt - 0.25)
    t0 = log["reached"].get(0, t[up[0]] if len(up) else t[0])
    t1 = log["reached"].get(seq_end, t[up[-1]] if len(up) else t[-1])
    return float(t1 - t0)


# ------------------------------------------------------------------ flying
def done_keys():
    keys = set()
    if os.path.exists(CACHE):
        for line in open(CACHE):
            if line.strip():
                r = json.loads(line)
                keys.add((r["site"], r["seed"], r["cap"], r["method"], r["sortie"], r["acc"]))
    return keys


def fly_fields(fields, sites=("Chakaria", "Nijhum Dwip"), cap=30, acc=1.0):
    from sitl_fly import PARAMS, Sitl, mission_items
    os.makedirs(LOGDIR, exist_ok=True)
    done = done_keys()
    sim = Sitl()
    for site in sites:
        u10 = E.SITES[site]
        cfg = E.base_cfg(capacity=cap)
        w5 = float(S.wind_at(5.0, u10, cfg["z0"]))
        sim.setup(dict(PARAMS, SIH_WIND_E=-w5, SIH_WIND_N=0.0))   # wind blows toward +x (east)
        table = OffsetTable(u10, cfg)
        for seed in fields:
            plan = routes(site, seed, cap)
            for m in METHODS:
                for k, sortie in enumerate(plan[m]):
                    key = (site, seed, cap, m, k, acc)
                    if key in done:
                        continue
                    t0 = time.time()
                    log = sim.fly(mission_items(waypoints(sortie, acc)))
                    seq_end = len(waypoints(sortie, acc)) + 1
                    t_sitl = flight_time(log, seq_end)
                    rel = releases(log, sortie, table, cfg.get("release_latency", 0.3))
                    np.savez_compressed(f"{LOGDIR}/{site[:4]}_{seed}_{cap}_{m}_{k}_{acc}.npz",
                                        **{a: log[a] for a in ("t", "x", "y", "z", "vx", "vy", "vz")})
                    r = dict(site=site, seed=seed, cap=cap, method=m, sortie=k, acc=acc,
                             n=len(sortie["targets"]), model_t=sortie["model_t"],
                             sitl_t=float(t_sitl), releases=rel)
                    with open(CACHE, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(f"{site} field {seed} {m:10s} sortie {k}: model {sortie['model_t']:6.1f} s"
                          f"  SITL {t_sitl:6.1f} s  (wall {time.time() - t0:4.0f} s)", flush=True)


def pilot():
    """One BEST sortie at Chakaria flown with several acceptance radii."""
    from sitl_fly import PARAMS, Sitl, mission_items
    site, seed, cap = "Chakaria", 0, 30
    u10 = E.SITES[site]
    cfg = E.base_cfg(capacity=cap)
    plan = routes(site, seed, cap)
    table = OffsetTable(u10, cfg)
    noise = noise_samples("flythrough_comp", u10, cfg, np.random.default_rng(0))
    sim = Sitl()
    sim.setup(dict(PARAMS, SIH_WIND_E=-float(S.wind_at(5.0, u10, cfg["z0"])), SIH_WIND_N=0.0))
    for m in ("BEST", "FLY-NN", "STOP-IDEAL"):
        sortie = plan[m][0]
        for acc in (0.5, 1.0, 2.0, 0.0):
            log = sim.fly(mission_items(waypoints(sortie, acc)))
            seq_end = len(waypoints(sortie, acc)) + 1
            t_sitl = flight_time(log, seq_end)
            rel = releases(log, sortie, table, 0.3)
            miss = np.array([r["miss"] for r in rel])
            hit = np.mean([np.mean(np.linalg.norm(mv + noise, axis=1) <= 0.5) for mv in miss])
            print(f"{m:10s} acc {acc:3.1f}: model {sortie['model_t']:6.1f} s  SITL {t_sitl:6.1f} s  "
                  f"miss median {np.median(np.linalg.norm(miss, axis=1)):.2f} m  "
                  f"max {np.max(np.linalg.norm(miss, axis=1)):.2f} m  hit {hit:.3f}  "
                  f"speed at release {np.mean([r['speed'] for r in rel]):.2f}", flush=True)


# ------------------------------------------------------------------ offboard trajectories
class TrajBuilder:
    """Turns a planned sortie into a minimum-time trajectory (pmm legs, straight approach,
    hover holds for stop-and-drop), sampled every dt seconds."""
    def __init__(self, cfg, dt=0.02, smooth=()):
        """smooth: box-filter widths in seconds (e.g. (0.3, 0.3)). Each pass averages the
        whole sortie's p, v and a over a moving window. Averages keep |v| <= V and |a| <= a_max,
        so the smoothed path is still feasible; jerk becomes bounded by ~2 a_max / width, and
        the sortie gets longer by only the sum of the widths (the filter tails at the ends)."""
        import pmm
        self.smooth = tuple(smooth)
        self.F = pmm.Feasibility()
        self.a, self.V, self.dt = cfg["accel"], P2.V, dt
        self.Lu, self.Tu = self.V ** 2 / self.a, self.V / self.a

    def _leg(self, p0, v0, p1, v1):
        """Minimum-time leg in metres/seconds. Returns knots (t, p, v, acc)."""
        Tn = self.F.min_time((p1 - p0) / self.Lu, v0 / self.V, v1 / self.V)
        Tn = Tn * (1 + 1e-4) + 1e-6
        tk, X, Vn, An = self.F.trajectory(Tn, (p1 - p0) / self.Lu, v0 / self.V, v1 / self.V)
        return tk * self.Tu, p0 + X * self.Lu, Vn * self.V, An * self.a

    def _straight(self, p0, p1, v0, v1):
        """Constant acceleration straight segment knots (used for the approach)."""
        d = np.linalg.norm(p1 - p0)
        T = d / self.V
        return np.array([0.0, T]), np.array([p0, p1]), np.array([v0, v1]), np.zeros((1, 2))

    def _rest_to_rest(self, p0, p1):
        d = np.linalg.norm(p1 - p0)
        if d < 1e-6:
            return np.array([0.0]), np.array([p0]), np.zeros((1, 2)), np.zeros((0, 2))
        e = (p1 - p0) / d
        a, V = self.a, self.V
        if d >= V * V / a:
            t1, tc = V / a, (d - V * V / a) / V
            tk = np.array([0, t1, t1 + tc, 2 * t1 + tc])
            s = np.array([0, V * V / (2 * a), d - V * V / (2 * a), d])
            sp = np.array([0, V, V, 0])
            ac = np.array([a, 0, -a])
        else:
            t1 = np.sqrt(d / a)
            tk = np.array([0, t1, 2 * t1])
            s = np.array([0, d / 2, d])
            sp = np.array([0, a * t1, 0])
            ac = np.array([a, -a])
        return tk, p0 + s[:, None] * e, sp[:, None] * e, ac[:, None] * e

    def build(self, sortie):
        """Returns dict(t, p, v, a) sampled, plus events: list of (t0, t1) release window
        per site (t0 == t1 for in-flight release at R)."""
        knots = []                                   # (tk, pk, vk, ak) with local times
        events = []
        T = 0.0

        def add(seg):
            nonlocal T
            tk, pk, vk, ak = seg
            knots.append((tk + T, pk, vk, ak))
            T += tk[-1]

        z = np.zeros(2)
        if "P" in sortie:                            # stop-and-drop
            pos = z
            for p in np.array(sortie["P"]):
                add(self._rest_to_rest(pos, p))
                events.append((T, T + HOLD))
                add((np.array([0.0, HOLD]), np.array([p, p]), np.zeros((2, 2)), np.zeros((1, 2))))
                pos = p
            add(self._rest_to_rest(pos, z))
        else:
            pos, vel = z, z
            for A_, R_, h in zip(np.array(sortie["A"]), np.array(sortie["R"]), sortie["heads"]):
                u = P2.unit(np.array([2 * np.pi * h / P2.D]))[0] * self.V
                add(self._leg(pos, vel, A_, u))
                add(self._straight(A_, R_, u, u))
                events.append((T, T))
                pos, vel = R_, u
            add(self._leg(pos, vel, z, z))
        # sample
        ts = np.arange(0.0, T + 1e-9, self.dt)
        P = np.zeros((len(ts), 2)); Vv = np.zeros_like(P); Ac = np.zeros_like(P)
        for tk, pk, vk, ak in knots:
            if len(tk) < 2:
                continue
            m = (ts >= tk[0]) & (ts <= tk[-1])
            j = np.clip(np.searchsorted(tk, ts[m], side="right") - 1, 0, len(tk) - 2)
            tau = ts[m] - tk[j]
            P[m] = pk[j] + vk[j] * tau[:, None] + 0.5 * ak[j] * tau[:, None] ** 2
            Vv[m] = vk[j] + ak[j] * tau[:, None]
            Ac[m] = ak[j]
        for w in self.smooth:                        # centred moving average, start/end at rest
            n = max(int(round(w / self.dt)), 1)
            if n < 2:
                continue
            box = np.ones(n) / n
            P = np.stack([np.convolve(np.r_[np.full(n - 1, P[0, k]), P[:, k], np.full(n - 1, P[-1, k])],
                                      box, "valid") for k in range(2)], axis=1)
            Vv = np.stack([np.convolve(np.r_[np.zeros(n - 1), Vv[:, k], np.zeros(n - 1)], box, "valid")
                           for k in range(2)], axis=1)
            Ac = np.stack([np.convolve(np.r_[np.zeros(n - 1), Ac[:, k], np.zeros(n - 1)], box, "valid")
                           for k in range(2)], axis=1)
            sh = (n - 1) * self.dt / 2               # output sample i is centred on input i - (n-1)/2
            ts = np.arange(len(P)) * self.dt
            T = ts[-1]
            events = [(e0 + sh, e1 + sh) for e0, e1 in events]
        return dict(t=ts, p=P, v=Vv, a=Ac, T=T, events=events)


def releases_offboard(log, sortie, traj, table, lat=0.3):
    """Two release rules at each site, using the logged (PX4 estimated) state:
    'timer'   - seed leaves at the planned time (open loop, servo latency compensated);
    'predict' - seed leaves when the landing point predicted from the current state is
                closest to the target (closed loop), searched within +-1 s of the plan."""
    t = log["t"] - log["t_start"]
    land = np.stack([log["x"], log["y"]], axis=1) + table(log["z"], log["vx"], log["vy"])
    plan_xy = traj["p"]
    out = []
    for (e0, e1), tgt in zip(traj["events"], np.array(sortie["targets"])):
        tm = 0.5 * (e0 + e1)
        i_t = int(np.argmin(np.abs(t - tm)))
        w = (t >= e0 - 1.0) & (t <= e1 + 1.0)
        d = np.linalg.norm(land[w] - tgt, axis=1)
        i_p = np.flatnonzero(w)[int(np.argmin(d))]
        k = int(np.argmin(np.abs(traj["t"] - tm)))
        track = float(np.hypot(log["x"][i_t] - plan_xy[k, 0], log["y"][i_t] - plan_xy[k, 1]))
        out.append(dict(miss_timer=(land[i_t] - tgt).tolist(), miss_pred=(land[i_p] - tgt).tolist(),
                        speed=float(np.hypot(log["vx"][i_t], log["vy"][i_t])),
                        z=float(log["z"][i_t]), track=track))
    return out


OFF_CACHE = "sitl_offboard_cache.jsonl"
LABEL = {"OURS": "ALNS"}


def fly_offboard(fields, sites=("Chakaria", "Nijhum Dwip"), cap=30, methods=METHODS, kdv=None,
                 cache=None, feedforward=False, approach=None, wind_est_std=0.5, smooth=(), aim_k=None):
    """kdv: simulated drag (SIH_KDV, N per m/s); None keeps the default 0.3 in sitl_fly.PARAMS.
    cache: results file (default OFF_CACHE)."""
    global OFF_CACHE
    from sitl_fly import PARAMS, Sitl
    if cache:
        OFF_CACHE = cache
    if kdv is not None:
        PARAMS = dict(PARAMS, SIH_KDV=kdv)
    global L
    if approach is not None:                     # longer straight run before each drop
        L = approach
        P2.L_APPROACH = approach
    kdv_now = PARAMS.get("SIH_KDV", 0.3)
    rng_w = np.random.default_rng(99)
    os.makedirs(LOGDIR, exist_ok=True)
    done = set()
    if os.path.exists(OFF_CACHE):
        for line in open(OFF_CACHE):
            if line.strip():
                r = json.loads(line)
                done.add((r["site"], r["seed"], r["cap"], r["method"], r["sortie"]))
    sim = Sitl()
    for site in sites:
        u10 = E.SITES[site]
        cfg = E.base_cfg(capacity=cap)
        sim.setup(dict(PARAMS, SIH_WIND_E=-float(S.wind_at(5.0, u10, cfg["z0"])), SIH_WIND_N=0.0))
        table = OffsetTable(u10, cfg)
        tb = TrajBuilder(cfg, smooth=smooth)
        for seed in fields:
            plan = routes(site, seed, cap)
            for m in methods:
                for k, sortie in enumerate(plan[m]):
                    if (site, seed, cap, m, k) in done:
                        continue
                    t0 = time.time()
                    tr = tb.build(sortie)
                    ff = None
                    if feedforward:              # estimated wind: true wind + 0.5 m/s error
                        w_true = np.array([S.wind_at(5.0, u10, cfg["z0"]), 0.0])
                        ff = dict(k=kdv_now, m=1.0, wind=w_true + rng_w.normal(0, wind_est_std, 2))
                    aim = None
                    if aim_k and "P" not in sortie:   # closed-loop lateral aiming
                        us = [P2.unit(np.array([2 * np.pi * h / P2.D]))[0] for h in sortie["heads"]]
                        aim = dict(events=[(e0, np.asarray(tg), u) for (e0, _), tg, u in
                                           zip(tr["events"], sortie["targets"], us)],
                                   table=table, K=aim_k, window=1.0, hold=0.3)
                    log = sim.fly_traj(tr, ff=ff, aim=aim)
                    rel = releases_offboard(log, sortie, tr, table)
                    np.savez_compressed(f"{LOGDIR}/off_{site[:4]}_{seed}_{cap}_{m}_{k}.npz",
                                        **{a: log[a] for a in ("t", "x", "y", "z", "vx", "vy", "vz")},
                                        t_start=log["t_start"], plan_t=tr["t"], plan_p=tr["p"])
                    r = dict(site=site, seed=seed, cap=cap, method=m, sortie=k,
                             n=len(sortie["targets"]), model_t=sortie["model_t"], traj_t=tr["T"],
                             releases=rel)
                    with open(OFF_CACHE, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    tr_err = np.median([x["track"] for x in rel])
                    mp_ = np.median([np.hypot(*x["miss_pred"]) for x in rel])
                    print(f"{site} field {seed} {m:10s} sortie {k}: model {sortie['model_t']:6.1f} s"
                          f"  trajectory {tr['T']:6.1f} s  track {tr_err:.2f} m  miss {mp_:.2f} m"
                          f"  (wall {time.time() - t0:3.0f} s)", flush=True)


# ------------------------------------------------------------------ analysis
def analyse(cache=None, turnaround=180.0):
    """Summary table (sitl_summary.csv) and figure (fig_sitl.png) from the offboard flights."""
    cache = cache or OFF_CACHE
    rows = [json.loads(l) for l in open(cache) if l.strip()]
    rng = np.random.default_rng(0)
    out = []
    miss_all = {}
    for site in dict.fromkeys(r["site"] for r in rows):
        u10 = E.SITES[site]
        cfg = E.base_cfg(capacity=rows[0]["cap"])
        nz = {"fly": noise_samples("flythrough_comp", u10, cfg, rng),
              "stop": noise_samples("stop_drop_5m_comp", u10, cfg, rng)}
        for m in METHODS:
            rs = [r for r in rows if r["site"] == site and r["method"] == m]
            if not rs:
                continue
            noise = nz["stop" if m.startswith("STOP") else "fly"]
            p_model = float(np.mean(np.linalg.norm(noise, axis=1) <= 0.5))
            rel = [x for r in rs for x in r["releases"]]
            mp = np.array([x["miss_pred"] for x in rel])
            mt = np.array([x["miss_timer"] for x in rel])
            hit_p = float(np.mean([np.mean(np.linalg.norm(v + noise, axis=1) <= 0.5) for v in mp]))
            hit_t = float(np.mean([np.mean(np.linalg.norm(v + noise, axis=1) <= 0.5) for v in mt]))
            n = sum(r["n"] for r in rs)
            t_model = sum(r["model_t"] for r in rs)
            t_traj = sum(r["traj_t"] for r in rs)
            k = len(rs)
            tr = np.array([x["track"] for x in rel])
            d = np.linalg.norm(mp, axis=1)
            miss_all[(site, m)] = d
            out.append(dict(
                site=site, method=m, fields=len({r["seed"] for r in rs}), sorties=k, seeds=n,
                model_flight_min=round(t_model / 60, 2), exact_traj_flight_min=round(t_traj / 60, 2),
                model_time_error_pct=round(100 * (t_model / t_traj - 1), 2),
                track_err_median_m=round(float(np.median(tr)), 3),
                track_err_p95_m=round(float(np.percentile(tr, 95)), 3),
                miss_median_m=round(float(np.median(d)), 3),
                miss_p95_m=round(float(np.percentile(d, 95)), 3),
                miss_timer_median_m=round(float(np.median(np.linalg.norm(mt, axis=1))), 3),
                hit_model=round(p_model, 3), hit_sitl=round(hit_p, 3), hit_sitl_timer=round(hit_t, 3),
                on_target_per_h_model=round(p_model * n / ((t_model + k * turnaround) / 3600), 1),
                on_target_per_h_sitl=round(hit_p * n / ((t_traj + k * turnaround) / 3600), 1)))
    import csv
    with open("sitl_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(o)
    fig_sitl(out, miss_all)
    return out


def fig_sitl(out, miss_all):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = dict(E.COL, **{"STOP-IDEAL": "#666666"})
    sites = list(dict.fromkeys(o["site"] for o in out))
    fig, axes = plt.subplots(1, len(sites) + 1, figsize=(4.2 * (len(sites) + 1), 3.8))
    for ax, site in zip(axes, sites):
        os_ = [o for o in out if o["site"] == site]
        for i, o in enumerate(os_):
            c = COL[o["method"]]
            ax.scatter([i - 0.12], [o["on_target_per_h_model"]], s=46, facecolor="white",
                       edgecolor=c, lw=2, zorder=3)
            ax.scatter([i + 0.12], [o["on_target_per_h_sitl"]], s=46, color=c, edgecolor="white",
                       lw=1.5, zorder=3)
            ax.text(i + 0.22, o["on_target_per_h_sitl"], f"{o['on_target_per_h_sitl']:.0f}",
                    fontsize=7, va="center", color=E.INK)
        ax.set_xticks(range(len(os_)), [LABEL.get(o["method"], o["method"]) for o in os_],
                      rotation=30, ha="right", fontsize=8)
        ax.set_xlim(-0.5, len(os_) - 0.3)
        ax.set_ylim(0, None)
        ax.set_title(f"{site}: seeds on target per hour", fontsize=9, color=E.INK)
        E.style(ax)
    axes[0].scatter([], [], s=40, facecolor="white", edgecolor=E.INK2, lw=2, label="model")
    axes[0].scatter([], [], s=40, color=E.INK2, label="PX4 SITL")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    ax = axes[-1]
    for m in METHODS:
        ds = [v for (s, mm), v in miss_all.items() if mm == m]
        if not ds:
            continue
        x = np.sort(np.concatenate(ds))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COL[m], lw=2, label=LABEL.get(m, m))
    ax.axvline(0.5, color=E.INK2, ls="--", lw=1)
    ax.text(0.52, 0.05, "hit radius 0.5 m", fontsize=7, color=E.INK2)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("release error in SITL before GNSS and gust noise (m)", fontsize=8, color=E.INK)
    ax.set_ylabel("share of seeds", fontsize=8, color=E.INK)
    ax.set_title("Where PX4-flown seeds would land", fontsize=9, color=E.INK)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    E.style(ax)
    fig.tight_layout()
    fig.savefig("fig_sitl.png", dpi=200)


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        pilot()
    elif "--analyse" in sys.argv:
        analyse()
    elif "--drag" in sys.argv:
        k = float(sys.argv[sys.argv.index("--drag") + 1])
        ffw = "--ff" in sys.argv
        appr = float(sys.argv[sys.argv.index("--approach") + 1]) if "--approach" in sys.argv else None
        tag = f"drag{k}" + ("_ff" if ffw else "") + (f"_appr{appr:g}" if appr else "")
        fly_offboard([0], methods=["BEST", "STOP-IDEAL"], kdv=k, feedforward=ffw, approach=appr,
                     cache=f"sitl_offboard_cache_{tag}.jsonl")
    elif "--smooth" in sys.argv or "--aim" in sys.argv:
        ws, k, tag = (), None, ""
        if "--smooth" in sys.argv:
            ws = tuple(float(a) for a in sys.argv[sys.argv.index("--smooth") + 1].split(","))
            tag += "smooth" + "_".join(f"{w:g}" for w in ws)
        if "--aim" in sys.argv:
            k = float(sys.argv[sys.argv.index("--aim") + 1])
            tag += ("_" if tag else "") + f"aim{k:g}"
        sites = ("Chakaria",) if "--chak" in sys.argv else ("Chakaria", "Nijhum Dwip")
        if "--nij" in sys.argv:
            sites = ("Nijhum Dwip",)
        fly_offboard([0], sites=sites, methods=["BEST"], smooth=ws, aim_k=k,
                     cache=f"sitl_offboard_cache_{tag}.jsonl")
    elif "--stopopt" in sys.argv:          # re-fly STOP-IDEAL with its own planned routes
        k = float(sys.argv[sys.argv.index("--stopopt") + 1])
        tag = "" if k == 0.3 else f"_drag{k:g}"
        fly_offboard([0], methods=["STOP-IDEAL"], kdv=k, cache=f"sitl_offboard_cache_stopopt{tag}.jsonl")
    elif "--offboard" in sys.argv:
        i = sys.argv.index("--offboard")
        fly_offboard([int(a) for a in sys.argv[i + 1:] if a.isdigit()])
    elif "--fields" in sys.argv:
        i = sys.argv.index("--fields")
        f = [int(a) for a in sys.argv[i + 1:] if a.isdigit()]
        acc = float(sys.argv[sys.argv.index("--acc") + 1]) if "--acc" in sys.argv else 1.0
        fly_fields(f, acc=acc)

