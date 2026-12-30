"""Fly the plans of the corner search in PX4 (same settings), directly from their planned accelerations."""
import sys, os, json, time, pickle, numpy as np
sys.path.insert(0, ".."); G = os.path.abspath(".") + "/"; os.chdir("..")
import sitl_validate as V, experiments as E, seeding_sim as S
from sitl_fly import PARAMS, Sitl
def build(so, dt=.02, run=.6):
    tk, pk, vk, ak, ev = [0.], [np.zeros(2)], [np.zeros(2)], [], []
    def seg(h, a): pk.append(pk[-1] + vk[-1]*h + .5*a*h*h); vk.append(vk[-1] + a*h); ak.append(a); tk.append(tk[-1] + h)
    for k, (T, A) in enumerate(zip(so["leg"], so["acc"])):
        for a in A: seg(T/len(A), a)
        if k < len(so["targets"]): seg(run, np.zeros(2)); ev.append((tk[-1], tk[-1]))
    tk, pk, vk, ak = map(np.array, (tk, pk, vk, ak)); ts = np.arange(0, tk[-1], dt); j = np.clip(np.searchsorted(tk, ts, side="right") - 1, 0, len(ak) - 1); u = (ts - tk[j])[:, None]
    return dict(t=ts, p=pk[j] + vk[j]*u + .5*ak[j]*u**2, v=vk[j] + ak[j]*u, a=ak[j], T=tk[-1], events=ev)
out = G + "sitl_speed.jsonl"; done = {tuple(json.loads(l)["key"]) for l in open(out)}; sim = Sitl()
for site in sys.argv[2].split(","):
    u = E.SITES[site]; sim.setup(dict(PARAMS, SIH_WIND_E=-float(S.wind_at(5.0, u, E.base_cfg()["z0"])), SIH_WIND_N=0.0)); tab = V.OffsetTable(u, E.base_cfg())
    for seed in map(int, sys.argv[1].split(",")):
        for cap in (100, 30):
            while not os.path.exists(G + f"crp_{site[:4]}_{cap}_{seed}.pkl"): time.sleep(10)
            time.sleep(2); r = pickle.load(open(G + f"crp_{site[:4]}_{cap}_{seed}.pkl", "rb"))
            for k in range(sum(m == "pol" for m, _ in r)):
                key = (site, seed, cap, "CR", k)
                if key in done: continue
                so = r["pol", k]; t0 = time.time(); tr = build(so); log = sim.fly_traj(tr); rel = V.releases_offboard(log, so, tr, tab)
                open(out, "a").write(json.dumps(dict(key=key, model_t=so["model_t"], traj_t=float(tr["T"]), speed=np.hypot(*np.array(so["U"]).T).round(1).tolist(), rel=rel)) + "\n")
                print(key, f"traj {tr['T']:.0f} miss {np.median([np.hypot(*x['miss_pred']) for x in rel]):.3f} p95 {np.percentile([np.hypot(*x['miss_pred']) for x in rel],95):.2f} wall {time.time()-t0:.0f}", flush=True)
