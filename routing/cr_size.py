"""Size test with the new method, 0.2 s per target; stopping drone from size2.jsonl"""
import json,os,pickle,numpy as np,cr,experiments as E
from safepool import SafePool
from size_final import field
if __name__=="__main__":
    fn="size4.jsonl"; done={(r["n"],r["cap"],r["seed"]) for r in map(json.loads,open(fn))} if os.path.exists(fn) else set(); O={(r["n"],r["cap"],r["seed"]):r for r in map(json.loads,open("size2.jsonl"))}
    with SafePool(2) as pool:
        for n in (50,100,200,300,500,1000):
            for sd in range(3):
                for cap in (30,100):
                    if n<cap or (n,cap,sd) in done: continue
                    X=field(n,sd); q,r=cr.plan(X,"Chakaria",cap,.2*n,sd,pool); o=O[n,cap,sd]; ph=r["hits"]/(r["flight"]+180*r["k"]); r.update(n=n,cap=cap,seed=sd,stop=o["stop"],k_stop=o["k_stop"],gain=ph/(n*q.p0/o["stop"]),longest=max(float(np.sum(t))+.6*len(z) for t,z in zip(q.T,q.r))); open(fn,"a").write(json.dumps(r)+"\n"); pickle.dump((q.r,q.U,q.T,q.Ac),open("size4_%d_%d_%d.pkl"%(n,cap,sd),"wb")); print(r,flush=True)
