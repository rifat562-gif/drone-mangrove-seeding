"""Fly one or more BEST sorties (Chakaria, field 0) with a variant; print release miss."""
import sys, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import sitl_validate as SV, sitl_fly as F, experiments as E, seeding_sim as S, planner_v2 as P2
variant = json.loads(sys.argv[1]); sorties = [int(a) for a in sys.argv[2].split(",")]
site = "Chakaria"; u10 = E.SITES[site]; cfg = E.base_cfg(capacity=30)
sim = F.Sitl()
sim.setup(dict(F.PARAMS, SIH_WIND_E=-float(S.wind_at(5.0, u10, cfg["z0"])), SIH_WIND_N=0.0,
               **variant.get("params", {})))
table = SV.OffsetTable(u10, cfg); tb = SV.TrajBuilder(cfg, smooth=tuple(variant.get("smooth", ())))
plan = SV.routes(site, 0, 30)
allm = []
for k in sorties:
    s = plan["BEST"][k]; tr = tb.build(s); aim = None
    if variant.get("K"):
        us = [P2.unit(np.array([2 * np.pi * h / P2.D]))[0] for h in s["heads"]]
        aim = dict(events=[(e0, np.asarray(tg), u) for (e0, _), tg, u in zip(tr["events"], s["targets"], us)],
                   table=table, K=variant["K"], window=variant.get("win", 1.0), hold=0.3)
    log = sim.fly_traj(tr, aim=aim)
    rel = SV.releases_offboard(log, s, tr, table)
    m = [np.hypot(*x["miss_pred"]) for x in rel]; allm += m
    print(variant, "sortie", k, "miss med", round(float(np.median(m)), 3), "share<0.2", round(float(np.mean(np.array(m) < 0.2)), 2),
          "track", round(float(np.median([x["track"] for x in rel])), 2), "T", round(tr["T"], 1), flush=True)
print("ALL", variant, round(float(np.median(allm)), 3), round(float(np.mean(np.array(allm) < 0.2)), 2), flush=True)
