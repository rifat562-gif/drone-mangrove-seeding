"""Fly one sortie at real-time speed (PX4_SIM_SPEED_FACTOR=1) and compare it with the
same sortie flown at 5x, to show the faster-than-real-time runs do not change results.
PX4 must be running at 1x."""
import json
import numpy as np
import experiments as E
import seeding_sim as S
import sitl_validate as V
from sitl_fly import PARAMS, Sitl

site, seed, cap, m, k = "Chakaria", 0, 30, "BEST", 0
cfg = E.base_cfg(capacity=cap)
u10 = E.SITES[site]
plan = V.routes(site, seed, cap)
sortie = plan[m][k]
tr = V.TrajBuilder(cfg).build(sortie)
sim = Sitl()
sim.setup(dict(PARAMS, SIH_WIND_E=-float(S.wind_at(5.0, u10, cfg["z0"])), SIH_WIND_N=0.0))
log = sim.fly_traj(tr)
rel = V.releases_offboard(log, sortie, tr, V.OffsetTable(u10, cfg))
ref = [json.loads(l) for l in open(V.OFF_CACHE)
       if '"%s"' % site in l and json.loads(l)["method"] == m and json.loads(l)["sortie"] == k][0]
out = {}
for name, rr in (("1x", rel), ("5x", ref["releases"])):
    out[name] = dict(track_median=float(np.median([x["track"] for x in rr])),
                     miss_median=float(np.median([np.hypot(*x["miss_pred"]) for x in rr])),
                     miss_p95=float(np.percentile([np.hypot(*x["miss_pred"]) for x in rr], 95)))
print(out)
json.dump(out, open("sitl_speedcheck.json", "w"), indent=1)
