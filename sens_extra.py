"""Extra sensitivity (reviewer requests): number of headings D, seed drag coefficient Cd,
hit radius. Chakaria, tank 30, fields 0-2, BEST vs STOP-IDEAL (seeds on target per hour).
    python sens_extra.py D 8        (one D value per process: D is fixed at import)
    python sens_extra.py cd 0.3
    python sens_extra.py hit 1.0
Appends rows to exp_sensitivity_extra.csv."""
import sys, os, csv, warnings
warnings.filterwarnings("ignore")
param, value = sys.argv[1], float(sys.argv[2])
import pmm
if param == "D":
    D = int(value)
    pmm.D = D
    if D != 12:
        pmm.Cost.__init__.__defaults__ = (f"pmm_table_D{D}.npz",)
import planner_v2 as P2
if param == "D":
    P2.D = D
import numpy as np
import planner_v3 as P3, planner_best as PB, experiments as E, seeding_sim as S

rows = []
for seed in range(3):
    over = {}
    if param == "cd":
        over["cd"] = value
    if param == "hit":
        over["hit_radius"] = value
    cfg = E.base_cfg(capacity=30, n_drops=6000, **over)
    rng = np.random.default_rng(seed + 77)
    sites = E.field(seed)
    hs, off = P3.offsets(E.SITES["Chakaria"], E.PAY, cfg)
    b = PB.best_plan(sites, 30, hs, off, cfg, rng)
    t_si, g_si = E.stop_ideal(sites, 30, cfg)
    p = E.hit_probs(E.SITES["Chakaria"], cfg, np.random.default_rng(99))
    tau = cfg["turnaround_s"]
    hb = p["fly"] * len(sites) / ((b["flight"] + len(b["groups"]) * tau) / 3600)
    hsi = p["stop_comp"] * len(sites) / ((t_si + len(g_si) * tau) / 3600)
    rows.append(dict(param=param, value=value, seed=seed, best_flight_min=round(b["flight"] / 60, 2),
                     stop_flight_min=round(t_si / 60, 2), p_fly=round(p["fly"], 3),
                     p_stop=round(p["stop_comp"], 3), ratio_BEST=round(hb / hsi, 4)))
    print(rows[-1], flush=True)
new = not os.path.exists("exp_sensitivity_extra.csv")
with open("exp_sensitivity_extra.csv", "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new:
        w.writeheader()
    w.writerows(rows)
