"""The method on the ten satellite layouts (0.2 s per target): python real5.py out.jsonl Q[,Q] [names]"""
import sys,os,json,pickle,cr
from safepool import SafePool
from real3 import NAMES,load
if __name__=="__main__":
    out,caps=sys.argv[1],[int(c) for c in sys.argv[2].split(",")]; names=sys.argv[3].split(",") if len(sys.argv)>3 else NAMES; done={(r["name"],r["cap"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for nm in names:                    # a new pool for every case keeps the memory small
            Z,X,site=load(nm); n=len(X)
            for cap in caps:
                if (nm,cap) in done: continue
                with SafePool(2) as pool: q,r=cr.plan(X,site,cap,.2*n,1,pool)
                r.update(name=nm,n=n,cap=cap,mode="corner",site=site); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump((q.r,q.U,q.T,q.Ac),open("real_%s_%d_corner.pkl"%(nm,cap),"wb")); print(r,flush=True)
