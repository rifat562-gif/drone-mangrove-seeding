"""Checker for the moving-drop-point routing benchmark. Needs only Python 3 and numpy.

    python check.py                      checks every file in solutions/
    python check.py my_solution.json     checks one file

A plan is accepted only if, when the drone is flown again from its accelerations alone,
  * every target is served once and no flight carries more than the capacity,
  * speed and acceleration stay inside the limits,
  * the drone flies straight at constant speed for the last `run_in` seconds before each drop,
  * every object lands within `tol` metres of its target (1 mm),
  * every number in the plan is finite,
  * every flight starts and ends at the base, at rest.
Score (seconds, smaller is better) = flight time + turnaround * flights + weight * sum(p0 - p(speed at drop)).
"""
import sys, json, glob, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def offset(I, v):
    """landing point minus release point, for release velocity v"""
    x, y = v[0]/I["v_max"], v[1]/I["v_max"]
    return np.array([sum(c*x**i*y**j for (i, j), c in zip(I["offset_powers"], I[k])) for k in ("offset_x", "offset_y")])

def p_hit(I, v):
    s = (v[0]**2 + v[1]**2)/I["v_max"]**2
    return I["p_hit"][0] + I["p_hit"][1]*s + I["p_hit"][2]*s*s

def check(I, sol, tol=0.001, rel=1e-4):
    """tol: metres (landing points, base) and metres per second (rest at the base); rel: share by which speed and acceleration may be over the limit (rounding)"""
    X = np.array(I["targets"], float); err = []; seen = []; T = pen = 0.; worst = 0.
    for f, fl in enumerate(sol["flights"]):
        q = [int(i) for i in fl["targets"]]; seen += q; p = np.array(I["base"], float); v = np.zeros(2); t = 0.
        if not q: err.append(f"flight {f}: no targets"); continue
        if min(q) < 0 or max(q) >= len(X): err.append(f"flight {f}: unknown target"); continue
        if len(q) > I["capacity"]: err.append(f"flight {f}: over capacity")
        if len(fl["legs"]) != len(q)+1: err.append(f"flight {f}: needs one leg per target plus the way home"); continue
        for k, leg in enumerate(fl["legs"]):
            a = np.array(leg["acc"], float); d = float(leg["time"])
            if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all() or not np.isfinite(d) or d < 0:
                err.append(f"flight {f} leg {k}: not a list of finite numbers"); p = p*np.nan; break
            h = d/len(a)
            if np.hypot(*a.T).max() > I["a_max"]*(1+rel): err.append(f"flight {f} leg {k}: too much acceleration")
            for z in a:                               # the speed peaks at the ends of each piece, so the ends are enough
                p = p + v*h + .5*z*h*h; v = v + z*h
                if np.hypot(*v) > I["v_max"]*(1+rel): err.append(f"flight {f} leg {k}: too fast"); break
            t += d
            if k < len(q):
                p = p + v*I["run_in"]; t += I["run_in"]; miss = np.hypot(*(p + offset(I, v) - X[q[k]])); worst = max(worst, miss); pen += I["p_hit"][0] - p_hit(I, v)
                if not miss <= tol: err.append(f"flight {f}: target {q[k]} missed by {1000*miss:.1f} mm")
        if not (np.hypot(*(p - I["base"])) <= tol and np.hypot(*v) <= tol): err.append(f"flight {f}: does not end at the base at rest")
        T += t
    if sorted(seen) != list(range(len(X))): err.append("targets not served exactly once")
    score = T + I["turnaround"]*len(sol["flights"]) + I["weight"]*pen
    if not np.isfinite(score): err.append("the score is not a finite number")
    return dict(score=score, flight_time=T, flights=len(sol["flights"]), worst_miss=worst, errors=err)

if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "solutions", "*.json"))):
        s = json.load(open(f)); I = json.load(open(os.path.join(HERE, "instances", s["instance"] + ".json"))); r = check(I, s); bad += bool(r["errors"])
        print(f"{s['instance']:<24} score {r['score']:9.1f}  flight {r['flight_time']:8.1f} s  flights {r['flights']:3d}  worst miss {1000*r['worst_miss']:.2f} mm  {'OK' if not r['errors'] else 'NOT VALID: ' + '; '.join(r['errors'][:3])}")
    sys.exit(bad > 0)
