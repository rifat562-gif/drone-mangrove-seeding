"""On-target seeds per hour from a SITL cache, without touching sitl_summary.csv."""
import sys, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import sitl_validate as SV, experiments as E

def summarise(cache, method="BEST", turnaround=180.0):
    rows = [json.loads(l) for l in open(cache) if l.strip()]
    rng = np.random.default_rng(0)
    out = {}
    for site in dict.fromkeys(r["site"] for r in rows):
        rs = [r for r in rows if r["site"] == site and r["method"] == method]
        if not rs:
            continue
        cfg = E.base_cfg(capacity=rs[0]["cap"])
        noise = SV.noise_samples("stop_drop_5m_comp" if method.startswith("STOP") else "flythrough_comp",
                                 E.SITES[site], cfg, rng)
        mp = np.array([x["miss_pred"] for r in rs for x in r["releases"]])
        hit = float(np.mean([np.mean(np.linalg.norm(v + noise, axis=1) <= 0.5) for v in mp]))
        n = sum(r["n"] for r in rs); T = sum(r["traj_t"] for r in rs); k = len(rs)
        out[site] = dict(sorties=k, miss_med=round(float(np.median(np.linalg.norm(mp, axis=1))), 3),
                         hit=round(hit, 3), flight_min=round(T / 60, 2),
                         per_h=round(hit * n / ((T + k * turnaround) / 3600), 1))
    return out

if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(c, summarise(c))
