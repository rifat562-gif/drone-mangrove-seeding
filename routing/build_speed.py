"""Minimum-time tables between release poses of different speeds (normalised, V=1, a=1). Coarse grid (quick test).
Interpolation keeps the largest corner at jumps, so a coarse grid can only hurt the variable-speed planner."""
import sys, time, numpy as np, multiprocessing as mp
sys.path.insert(0, "..")
import pmm
R = np.unique(np.concatenate([pmm.R_GRID[::2], [10.0]])); PH = np.radians([0,2,5,10,15,25,35,45,60,75,90,105,120,135,150,165,180])
SP = [1.0, 0.7, 0.4]; _F = None
def cell(a):
    global _F
    if _F is None: _F = pmm.Feasibility()
    v0, v1, k, r, ph = a; dh = 2*np.pi*k/12
    return _F.min_time(r*np.array([np.cos(ph), np.sin(ph)]), [v0, 0.0], [v1*np.cos(dh), v1*np.sin(dh)])
if __name__ == "__main__":
    out = {}; t = time.time()
    with mp.Pool(2) as p:
        for v1 in SP:                                   # from rest to speed v1 (frame: end heading)
            out[f"rest_{v1}"] = np.array(p.map(cell, [(0.0, v1, 0, r, ph) for r in R for ph in PH], chunksize=20)).reshape(len(R), len(PH))
        for i, v0 in enumerate(SP):
            for v1 in SP[i:]:                            # the slow -> fast half follows by time reversal
                jobs = [(v0, v1, k, r, ph) for k in range(12) for r in R for ph in PH]
                out[f"move_{v0}_{v1}"] = np.array(p.map(cell, jobs, chunksize=20)).reshape(12, len(R), len(PH))
                print(v0, v1, len(jobs), round(time.time()-t), "s nan", np.isnan(out[f"move_{v0}_{v1}"]).sum(), flush=True)
                np.savez_compressed("speed_tables.npz", r=R, phi=PH, sp=SP, **out)
    print("done", flush=True)
