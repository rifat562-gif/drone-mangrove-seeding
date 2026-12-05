"""
Week 1-2 starter: seed-ball fall simulator + "fly-low" go/no-go test.

Question this answers:
    Does planned, wind-compensated release beat the current practice of
    stopping and dropping from 5 m (Lee et al., JFR 2026) in expected hits
    per hour? If the gain is small, change the framing before building more.

Strategies compared (all over the same microsites and the same tour order):
    stop_drop_5m        stop above the target at 5 m, drop (current practice)
    stop_drop_5m_comp   same, but shift the hover point upwind for mean wind
    flythrough_nocomp   keep flying, release when directly over the target
    flythrough_comp     keep flying, release early to cancel forward speed + wind
    flythrough_comp_15m same as above, but from 15 m and faster

Physics: point mass with quadratic drag, log wind profile, frozen gust per drop.
All parameters are in CONFIG below. Every number there is an assumption to check
against the literature before the paper (see notes next to each).

Run:  python3 seeding_sim.py
Needs numpy and matplotlib.
"""

import csv
import numpy as np

CONFIG = {
    # air and seed ball
    "g": 9.81,
    "rho_air": 1.225,          # kg/m^3, sea level
    "cd": 0.47,                # sphere drag coefficient
    "ball_density": 1200.0,    # kg/m^3, clay-soil seed ball (assumption)

    # wind
    "z0": 0.001,               # m, roughness length for open mudflat (assumption)
    "turb_intensity": 0.20,    # gust std / mean wind (assumption)
    "wind_est_std": 0.5,       # m/s per component, error of onboard wind estimate

    # drone and release errors
    "pos_std": 0.25,           # m per axis, position error (fits Lee: 95% within ~0.66 m)
    "release_jitter": 0.03,    # s, release timing std when flying through
    "accel": 3.0,              # m/s^2, drone accel/decel
    "hover_settle": 1.5,       # s, settle time before a stop-and-drop release
    "battery_s": 15 * 60,      # s usable flight per battery (Lee: 18 min, no payload)
    "turnaround_s": 180,       # s battery swap + reload
    "capacity": 30,            # seed balls per sortie (Lee tank: >= 30)

    # field
    "n_sites": 300,
    "field_m": 150.0,          # square side, base at (0, 0)
    "hit_radius": 0.5,         # m, microsite radius

    # Monte Carlo
    "n_drops": 4000,
    "dt": 0.002,
    "seed": 7,
}

STRATEGIES = {
    #  name                  altitude m, cruise m/s, release speed m/s, compensate, stop
    "stop_drop_5m":         dict(h=5.0,  cruise=8.0, v_rel=0.0, comp=False, stop=True),
    "stop_drop_5m_comp":    dict(h=5.0,  cruise=8.0, v_rel=0.0, comp=True,  stop=True),
    "flythrough_nocomp":    dict(h=5.0,  cruise=5.0, v_rel=5.0, comp=False, stop=False),
    "flythrough_comp":      dict(h=5.0,  cruise=5.0, v_rel=5.0, comp=True,  stop=False),
    "flythrough_comp_15m":  dict(h=15.0, cruise=8.0, v_rel=8.0, comp=True,  stop=False),
}


def wind_at(z, u10, z0):
    """Log wind profile, clipped near the ground."""
    z = np.maximum(z, z0 * 1.01)
    return u10 * np.log(z / z0) / np.log(10.0 / z0)


def fall_offsets(h, v_drone, heading, wind_dir, u10, gust_xy, mass, cfg):
    """
    Integrate many falls at once. Returns horizontal landing offsets (n, 2)
    relative to the release point.
    v_drone: release ground speed (scalar), heading/wind_dir: arrays (n,) in rad.
    gust_xy: (n, 2) frozen gust added to the mean wind.
    """
    n = heading.shape[0]
    d = (6 * mass / (np.pi * cfg["ball_density"])) ** (1 / 3)
    k = 0.5 * cfg["rho_air"] * cfg["cd"] * (np.pi * d * d / 4) / mass

    pos = np.zeros((n, 3))
    pos[:, 2] = h
    vel = np.zeros((n, 3))
    vel[:, 0] = v_drone * np.cos(heading)
    vel[:, 1] = v_drone * np.sin(heading)
    wdir = np.stack([np.cos(wind_dir), np.sin(wind_dir)], axis=1)

    landed = np.zeros(n, dtype=bool)
    out = np.zeros((n, 2))
    dt = cfg["dt"]
    for _ in range(int(20 / dt)):
        active = ~landed
        if not active.any():
            break
        z = pos[active, 2]
        w = np.zeros((active.sum(), 3))
        w[:, :2] = wdir[active] * wind_at(z, u10, cfg["z0"])[:, None] + gust_xy[active]
        vrel = vel[active] - w
        speed = np.linalg.norm(vrel, axis=1, keepdims=True)
        acc = -k * speed * vrel
        acc[:, 2] -= cfg["g"]
        vel[active] += acc * dt
        pos[active] += vel[active] * dt
        just = active.copy()
        just[active] = pos[active, 2] <= 0
        out[just] = pos[just, :2]
        landed |= just
    return out


def hit_probability(strategy, u10, mass, cfg, rng):
    s = STRATEGIES[strategy]
    n = cfg["n_drops"]
    heading = rng.uniform(0, 2 * np.pi, n)       # tours fly every direction
    wind_dir = np.zeros(n)                        # wind along +x; heading is relative
    v = s["v_rel"]

    # true conditions: mean wind + frozen gust
    sigma_g = cfg["turb_intensity"] * wind_at(s["h"] / 2, u10, cfg["z0"])
    gust = rng.normal(0, 1, (n, 2)) * sigma_g
    actual = fall_offsets(s["h"], v, heading, wind_dir, u10, gust, cfg=cfg, mass=mass)

    if s["comp"]:
        # planner predicts the offset with its (noisy) wind estimate, no gust
        est_err = rng.normal(0, cfg["wind_est_std"], (n, 2))
        predicted = fall_offsets(s["h"], v, heading, wind_dir, u10, est_err,
                                 cfg=cfg, mass=mass)
    else:
        predicted = np.zeros((n, 2))

    err = actual - predicted
    err += rng.normal(0, cfg["pos_std"], (n, 2))
    if v > 0:
        jitter = rng.normal(0, cfg["release_jitter"], n) * v
        err[:, 0] += jitter * np.cos(heading)
        err[:, 1] += jitter * np.sin(heading)

    dist = np.linalg.norm(err, axis=1)
    return float(np.mean(dist <= cfg["hit_radius"])), float(np.percentile(dist, 95))


def nearest_neighbor_sorties(sites, cfg, s):
    """Greedy tours from the base. Returns total time (s) and sites seeded."""
    remaining = list(range(len(sites)))
    base = np.zeros(2)
    total_time, seeded, sorties = 0.0, 0, 0
    cruise, a = s["cruise"], cfg["accel"]
    stop_cost = (cruise / a + cfg["hover_settle"]) if s["stop"] else 0.0

    while remaining:
        sorties += 1
        pos, prev_dir, t, load = base.copy(), None, 0.0, 0
        while remaining and load < cfg["capacity"]:
            d = [np.linalg.norm(sites[i] - pos) for i in remaining]
            j = int(np.argmin(d))
            nxt = sites[remaining[j]]
            leg = nxt - pos
            dist = np.linalg.norm(leg)
            turn = 0.0
            if not s["stop"] and prev_dir is not None and dist > 0:
                cosang = np.dot(prev_dir, leg / dist)
                # full reversal = stop + restart; turn_factor scales this penalty
                turn = cfg.get("turn_factor", 1.0) * (1 - cosang) / 2 * 2 * cruise / a
            leg_t = dist / cruise + stop_cost + turn
            back_t = np.linalg.norm(nxt - base) / cruise
            if t + leg_t + back_t > cfg["battery_s"]:
                break
            t += leg_t
            pos = nxt
            prev_dir = leg / dist if dist > 0 else prev_dir
            remaining.pop(j)
            load += 1
            seeded += 1
        t += np.linalg.norm(pos - base) / cruise
        total_time += t + cfg["turnaround_s"]
    return total_time, seeded, sorties


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    sites = rng.uniform(5, cfg["field_m"], (cfg["n_sites"], 2))

    winds = [0.0, 3.0, 6.0]                 # m/s at 10 m
    masses = [0.002, 0.005, 0.0175]          # kg; 17.5 g = Lee et al. seed ball

    mission = {}
    for name, s in STRATEGIES.items():
        mission[name] = nearest_neighbor_sorties(sites, cfg, s)

    rows = []
    for m in masses:
        for u in winds:
            for name in STRATEGIES:
                p, r95 = hit_probability(name, u, m, cfg, rng)
                t, n_seeded, n_sorties = mission[name]
                hits_per_hour = p * n_seeded / (t / 3600)
                rows.append(dict(mass_g=m * 1000, wind_10m=u, strategy=name,
                                 p_hit=round(p, 3), r95_m=round(r95, 2),
                                 sorties=n_sorties, mission_min=round(t / 60, 1),
                                 hits_per_hour=round(hits_per_hour, 1)))

    with open("fly_low_test_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # console summary
    print(f"{'mass g':>6} {'wind':>5} {'strategy':<22} {'P(hit)':>7} {'r95 m':>6} "
          f"{'sorties':>7} {'min':>6} {'hits/h':>7}")
    for r in rows:
        print(f"{r['mass_g']:>6.1f} {r['wind_10m']:>5.1f} {r['strategy']:<22} "
              f"{r['p_hit']:>7.3f} {r['r95_m']:>6.2f} {r['sorties']:>7} "
              f"{r['mission_min']:>6.1f} {r['hits_per_hour']:>7.1f}")

    # figure: hits per hour vs wind, one panel per seed-ball mass
    fig, axes = plt.subplots(1, len(masses), figsize=(12, 3.6), sharey=True)
    for ax, m in zip(axes, masses):
        for name in STRATEGIES:
            ys = [r["hits_per_hour"] for r in rows
                  if r["mass_g"] == m * 1000 and r["strategy"] == name]
            ax.plot(winds, ys, marker="o", label=name)
        ax.set_title(f"seed ball {m * 1000:g} g")
        ax.set_xlabel("wind at 10 m (m/s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("expected hits per hour")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fly_low_test.png", dpi=150)
    print("\nSaved fly_low_test_results.csv and fly_low_test.png")


if __name__ == "__main__":
    main()
