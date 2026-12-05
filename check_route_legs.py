"""
Check the leg-time table where it matters most: on the legs of OPTIMISED routes (an
optimiser seeks out any place where a cost table is too low). Every leg of every
sortie is re-solved exactly (pmm.Feasibility) and compared with the table.

    python check_route_legs.py [seeds...]      -> route_leg_check.csv and a summary
"""
import csv
import sys

import numpy as np

import experiments as E
import planner_v2 as P2
import pmm
import sitl_validate as V


def exact_sortie(sortie, c, F):
    """Exact minimum time of a planned in-flight sortie (s), and per-leg (table, exact)."""
    A, R = np.array(sortie["A"]), np.array(sortie["R"])
    U = P2.unit(2 * np.pi * np.array(sortie["heads"]) / P2.D)
    hs = np.arctan2(U[:, 1], U[:, 0])
    legs = []
    tab = c.from_rest_time(A[:1], hs[:1])[0]
    legs.append((tab, F.min_time(A[0] / c.L, [0, 0], U[0]) * c.Tu))
    for i in range(len(A) - 1):
        k = int(round((hs[i + 1] - hs[i]) / (2 * np.pi / P2.D))) % P2.D
        tab = c.move_time((A[i + 1] - R[i])[None], hs[i:i + 1], np.array([k]))[0]
        legs.append((tab, F.min_time((A[i + 1] - R[i]) / c.L, U[i], U[i + 1]) * c.Tu))
    tab = c.to_rest_time(-R[-1:], hs[-1:])[0]
    legs.append((tab, F.min_time(-R[-1] / c.L, U[-1], [0, 0]) * c.Tu))
    appr = len(A) * P2.L_APPROACH / P2.V
    legs = np.array(legs)
    return legs[:, 1].sum() + appr, legs


def main(seeds=(0, 1), sites=("Chakaria", "Nijhum Dwip"), cap=30):
    cfg = E.base_cfg(capacity=cap)
    c, F = P2.pmm_cost(cfg), pmm.Feasibility()
    rows = []
    for site in sites:
        for seed in seeds:
            plan = V.routes(site, seed, cap)
            for m in ("BEST", "OURS", "FLY-NN"):
                model = sum(s["model_t"] for s in plan[m])
                exact, legs = 0.0, []
                for s in plan[m]:
                    t, lg = exact_sortie(s, c, F)
                    exact += t
                    legs.append(lg)
                legs = np.vstack(legs)
                err = legs[:, 0] - legs[:, 1]
                rows.append(dict(site=site, seed=seed, method=m, model_min=round(model / 60, 3),
                                 exact_min=round(exact / 60, 3),
                                 total_err_pct=round(100 * (model / exact - 1), 3),
                                 legs=len(err), leg_mean_abs_err_s=round(float(np.mean(np.abs(err))), 4),
                                 leg_max_under_s=round(float(-err.min()), 3),
                                 leg_max_over_s=round(float(err.max()), 3),
                                 legs_off_by_more_than_0p1s=int(np.sum(np.abs(err) > 0.1))))
                print(rows[-1], flush=True)
    with open("route_leg_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    s = [int(a) for a in sys.argv[1:] if a.isdigit()]
    main(seeds=s or (0, 1))
