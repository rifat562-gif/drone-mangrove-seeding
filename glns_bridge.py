"""
Run the published GLNS solver (Smith and Imeson, Computers & Operations Research 2017,
https://github.com/stephenlsmith/GLNS.jl) on our pose GTSP, unchanged.

Encoding (asymmetric GTSP in GTSPLIB format):
  vertex 1                  the base (a set of its own)
  vertex 2 + i*D + h        site i released with heading h (set i + 2 holds its D headings)
  weight (i,h)->(j,h2)      C[i, j, h, h2];  base->(j,h2) = st[j,h2];  (i,h)->base = en[i,h]
Weights are integers in milliseconds (GLNS reads integers). The tour GLNS returns is then
scored with the same float costs as every other method.

Julia and GLNS: set GLNS_SRC to the GLNS.jl/src folder and JULIA to the julia binary.
Many instances are solved in one Julia process (Julia compiles on first use).
"""
import os
import re
import subprocess
import tempfile
import time

import numpy as np

import planner_v2 as P2

JULIA = os.environ.get("JULIA", "/opt/julia/bin/julia")
GLNS_SRC = os.environ.get("GLNS_SRC", "/opt/GLNS.jl/src")
SCALE = 1000.0


def write_gtsp(path, C, st, en):
    n, D = st.shape
    N = 1 + n * D
    W = np.zeros((N, N), dtype=np.int64)
    W[0, 1:] = np.round(st.reshape(-1) * SCALE)
    W[1:, 0] = np.round(en.reshape(-1) * SCALE)
    # C[i, j, h, h2] -> W[1 + i*D + h, 1 + j*D + h2]
    W[1:, 1:] = np.round(C.transpose(0, 2, 1, 3).reshape(n * D, n * D) * SCALE)
    big = int(W.max()) * 10 + 1
    for i in range(n):                     # no edges inside a set
        W[1 + i * D:1 + (i + 1) * D, 1 + i * D:1 + (i + 1) * D] = big
    with open(path, "w") as f:
        f.write(f"NAME : pose_gtsp\nTYPE : AGTSP\nDIMENSION : {N}\nGTSP_SETS : {n + 1}\n"
                "EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n")
        np.savetxt(f, W, fmt="%d")
        f.write("GTSP_SET_SECTION:\n1 1 -1\n")
        for i in range(n):
            ids = " ".join(str(2 + i * D + h) for h in range(D))
            f.write(f"{i + 2} {ids} -1\n")
        f.write("EOF\n")


def read_tour(path, n, D):
    txt = open(path).read()
    m = re.search(r"Tour\s*:\s*\[([^\]]*)\]", txt)
    tour = [int(x) for x in m.group(1).replace(",", " ").split()]
    k = tour.index(1)
    tour = tour[k + 1:] + tour[:k]                 # start after the base
    order = [(v - 2) // D for v in tour]
    heads = [(v - 2) % D for v in tour]
    t = re.search(r"Solver Time\s*:\s*([0-9.eE+-]+)", txt)
    return order, heads, float(t.group(1)) if t else np.nan


def solve_many(instances, mode="default", extra=""):
    """instances: list of (C, st, en). Returns list of (order, heads, cost, solver_s)."""
    tmp = tempfile.mkdtemp(prefix="glns_")
    files = []
    for k, (C, st, en) in enumerate(instances):
        p = os.path.join(tmp, f"inst{k}.gtsp")
        write_gtsp(p, C, st, en)
        files.append(p)
    code = ("push!(LOAD_PATH, \"%s\"); using GLNS; "
            "for f in ARGS; GLNS.solver(f, mode=\"%s\", output=f*\".tour\", verbose=0%s); end"
            % (GLNS_SRC, mode, extra))
    subprocess.run([JULIA, "--startup-file=no", "-e", code] + files, check=True,
                   stdout=subprocess.DEVNULL)
    out = []
    for (C, st, en), p in zip(instances, files):
        n, D = st.shape
        order, heads, ts = read_tour(p + ".tour", n, D)
        out.append((order, heads, P2.tour_time(order, heads, C, st, en), ts))
    return out


if __name__ == "__main__":
    import experiments as E
    import planner_v3 as P3
    cfg = E.base_cfg(capacity=30)
    sites = E.field(0)
    hs, off = P3.offsets(E.SITES["Chakaria"], E.PAY, cfg)
    g = P2.sorties_nn(sites, 30)[0]
    C, st, en = P2.build_costs(sites[g], hs, off, cfg)
    t0 = time.time()
    res = solve_many([(C, st, en)])
    print("GLNS default:", round(res[0][2], 2), "s tour, solver", res[0][3], "s, wall", round(time.time() - t0, 1))
    print("GLKH        :", round(P2.glkh(C, st, en)[2], 2))
    print("DP on NN    :", round(P2.dp_headings(list(range(len(g))), C, st, en)[0], 2))
