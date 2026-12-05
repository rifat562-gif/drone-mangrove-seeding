"""
Sensitivity check: does "fly-through with compensation" still beat the best
stop-and-drop method when my guessed settings change?

Changes one setting at a time from the CONFIG defaults in seeding_sim.py.
Reports the speed-up = hits per hour (fly-through) / hits per hour (best stop-and-drop).
Speed-up above 1.0 means fly-through still wins.

Run:  python3 sensitivity.py
"""

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seeding_sim as S

WIND = 6.0        # m/s, strong but common on the coast
MASS = 0.0175     # kg, Lee et al. seed ball
CAPACITIES = [30, 100]

SWEEPS = {
    "release_jitter": [0.01, 0.03, 0.06, 0.10],   # s
    "wind_est_std":   [0.25, 0.5, 1.0, 2.0],      # m/s
    "turb_intensity": [0.10, 0.20, 0.30, 0.40],   # gust std / mean wind
    "turn_factor":    [0.5, 1.0, 2.0, 3.0],       # x the default turn penalty
    "hover_settle":   [0.5, 1.5, 3.0],            # s (helps or hurts stop-and-drop)
    "turnaround_s":   [60, 180, 300],             # s battery swap + reload
}


def hits_per_hour(name, cfg, sites, rng):
    p, _ = S.hit_probability(name, WIND, MASS, cfg, rng)
    t, n, _ = S.nearest_neighbor_sorties(sites, cfg, S.STRATEGIES[name])
    return p * n / (t / 3600), p


def main():
    base = dict(S.CONFIG)
    base["n_drops"] = 3000
    rng = np.random.default_rng(11)
    sites = rng.uniform(5, base["field_m"], (base["n_sites"], 2))

    rows = []
    for param, values in SWEEPS.items():
        for v in values:
            for cap in CAPACITIES:
                cfg = dict(base)
                cfg[param] = v
                cfg["capacity"] = cap
                fly, p_fly = hits_per_hour("flythrough_comp", cfg, sites, rng)
                stop, _ = hits_per_hour("stop_drop_5m", cfg, sites, rng)
                stop_c, _ = hits_per_hour("stop_drop_5m_comp", cfg, sites, rng)
                best_stop = max(stop, stop_c)
                rows.append(dict(param=param, value=v, capacity=cap,
                                 p_hit_flythrough=round(p_fly, 3),
                                 flythrough_per_h=round(fly, 1),
                                 best_stop_per_h=round(best_stop, 1),
                                 speedup=round(fly / best_stop, 2)))

    with open("sensitivity_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"{'setting':<15} {'value':>6} {'tank':>5} {'P(hit) fly':>10} "
          f"{'fly/h':>7} {'stop/h':>7} {'speed-up':>8}")
    for r in rows:
        print(f"{r['param']:<15} {r['value']:>6} {r['capacity']:>5} "
              f"{r['p_hit_flythrough']:>10.3f} {r['flythrough_per_h']:>7.1f} "
              f"{r['best_stop_per_h']:>7.1f} {r['speedup']:>8.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    for ax, (param, values) in zip(axes.flat, SWEEPS.items()):
        for cap in CAPACITIES:
            ys = [r["speedup"] for r in rows
                  if r["param"] == param and r["capacity"] == cap]
            ax.plot(values, ys, marker="o", label=f"tank {cap}")
        ax.axhline(1.0, color="grey", ls="--", lw=1)
        ax.set_title(param)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("speed-up (fly-through / best stop)")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Sensitivity at wind {WIND:g} m/s, seed ball {MASS * 1000:g} g "
                 "(above the dashed line = fly-through wins)")
    fig.tight_layout()
    fig.savefig("sensitivity.png", dpi=150)
    print("\nSaved sensitivity_results.csv and sensitivity.png")


if __name__ == "__main__":
    main()
