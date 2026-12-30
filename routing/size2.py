"""Size test with the final method: 0.2 s per target, shortest routes with n/30 s each; stopping drone with the same solver (n/15 s)."""
import json,os,numpy as np,rti,full as Fu,experiments as E
from safepool import SafePool
from size_final import field
from stop_hgs import stop
def st(a): return stop(*a)
if __name__=="__main__":
    fn="size2.jsonl"; done={(r["n"],r["cap"],r["seed"]) for r in map(json.loads,open(fn))} if os.path.exists(fn) else set()
    with SafePool(2) as pool:
        for n in (50,100,200,300,500,1000):
            for sd in range(3):
                T=None
                for cap in (30,100):
                    if n<cap or (n,cap,sd) in done: continue
                    X=field(n,sd); 
                    if T is None: T=dict(zip((30,100),pool.map(st,[(X,c,max(4.,n/15),1) for c in (30,100) if n>=c],chunksize=1)))
                    rti.SEC=max(2.,n/30); q,r=rti.plan(X,"Chakaria",cap,"restarts",.2*n,sd,pool); fs,ks=T[cap]; js=fs+1.8*n+180*ks; ph=r["hits"]/(r["flight"]+180*r["k"]); r.update(n=n,cap=cap,seed=sd,stop=js,k_stop=ks,gain=ph/(n*q.p0/js),longest=max(float(np.sum(t))+.6*len(z) for t,z in zip(q.T,q.r))); open(fn,"a").write(json.dumps(r)+"\n"); print({k:v for k,v in r.items() if k!="tries"},len(r["tries"]),flush=True)
