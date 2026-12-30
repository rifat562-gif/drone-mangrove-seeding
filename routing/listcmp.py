"""The same two orders priced twice: order of a 12 s search over 36 listed velocities, and shortest routes (HGS-CVRP, 10 s). Cost with the best listed velocities, and with free velocities."""
import json,numpy as np,experiments as E,full as Fu,pg3 as pg
from safepool import SafePool
from sj import tuned
from hg import hgs
if __name__=="__main__":
    with SafePool(2) as pool:
        for sd in range(20):
            X=E.field(sd); R=pool.map(hgs,[(X,c,10.,1000*sd+1) for c in (30,100)],chunksize=1)
            for cap,(d,b) in zip((30,100),R):
                S=Fu.Start("Chakaria",cap,X); o,l,_,_=pg.ils(S.I,S.s0,12.,seed=sd,temp0=2.); l=[list(map(int,z)) for z in l]; r=dict(cap=cap,seed=sd); L=lambda q: float(sum(np.hypot(*np.diff(np.vstack([[0,0],X[z],[0,0]]),axis=0).T).sum() for z in q))
                for nm,q in (("short",b),("list",l)): S.I.bind(); q=[min((list(z),list(z)[::-1]),key=S.I.route_cost) for z in q]; r[nm+"_listed"]=float(S.I.objective(q)); s=tuned(S,q,pool); r[nm+"_free"]=float(s.total()) if s else None; r[nm+"_dist"]=L(q)
                open("listcmp.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,1) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
