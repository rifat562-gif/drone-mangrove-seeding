"""Leg-time tables for other numbers of headings D (sensitivity to D).
Rows (heading changes) already in another table are reused; only new angles are solved.
    python build_D_tables.py 8 24 16   -> pmm_table_D8.npz, pmm_table_D24.npz, pmm_table_D16.npz"""
import sys, time, numpy as np, multiprocessing as mp
import pmm

_F = None
def _cell(args):
    global _F
    if _F is None:
        _F = pmm.Feasibility()
    r, ph, dh = args
    p = r * np.array([np.cos(ph), np.sin(ph)])
    return _F.min_time(p, [1.0, 0.0], [np.cos(dh), np.sin(dh)])

def rows_known():
    known = {}
    import glob
    for f in ["pmm_table.npz"] + glob.glob("pmm_table_D*.npz"):
        z = np.load(f); D = int(z["D"])
        for k in range(D):
            known[round((360.0 * k / D) % 360, 6)] = z["move"][k]
        rest = z["rest"]
    return known, rest

if __name__ == "__main__":
    for D in [int(a) for a in sys.argv[1:]]:
        known, rest = rows_known()
        need = [k for k in range(D) if round((360.0 * k / D) % 360, 6) not in known]
        print(f"D={D}: {len(need)} new heading changes of {D}", flush=True)
        jobs = [(r, ph, 2 * np.pi * k / D) for k in need for r in pmm.R_GRID for ph in pmm.PHI_GRID]
        t0 = time.time()
        with mp.Pool(2) as pool:
            out = np.array(list(pool.imap(_cell, jobs, chunksize=45)))
        new = out.reshape(len(need), len(pmm.R_GRID), len(pmm.PHI_GRID))
        move = np.empty((D, len(pmm.R_GRID), len(pmm.PHI_GRID)))
        for k in range(D):
            a = round((360.0 * k / D) % 360, 6)
            move[k] = new[need.index(k)] if k in need else known[a]
        np.savez_compressed(f"pmm_table_D{D}.npz", move=move, rest=rest, r=pmm.R_GRID, phi=pmm.PHI_GRID, D=D)
        print(f"D={D} saved in {time.time() - t0:.0f} s, NaN {np.isnan(move).sum()}", flush=True)
