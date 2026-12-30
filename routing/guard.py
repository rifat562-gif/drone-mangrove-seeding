"""The method also frees the velocities for the shortest routes of its first step, so that it cannot end behind them.  This safeguard was added after the runs on the random fields, the satellite layouts and Fig. 3.
Here it is applied to them afterwards: same time and random numbers for the first step as in cr.py and rule5.py.   python guard.py main|real|rule  -> guard.jsonl  (start: best value from the shortest routes, method: value without the safeguard)"""
import sys,os,json,pickle
if sys.argv[1]=="rule": os.environ["LAMS"]="0,0"
import numpy as np
from safepool import SafePool
from hg import hgs
OUT="guard.jsonl"; kind=sys.argv[1]; done={tuple(r["key"]) for r in map(json.loads,open(OUT))} if os.path.exists(OUT) else set()
def routes(pool,X,cap,th,seeds): return [[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X,cap,th,s) for s in seeds],chunksize=1)]
def put(key,start,method,**k): r=dict(key=key,start=float(start),method=float(method),**k); open(OUT,"a").write(json.dumps(r)+"\n"); print(key,"start %.2f method %.2f"%(start,method),"START BETTER" if start<method else "",flush=True)
if __name__=="__main__":
    if kind in ("main","real"):
        import experiments as E; from sj import tuned,Light
        if kind=="main": L=[((r["site"],r["cap"],r["seed"]),r["final"],r["seed"]) for r in map(json.loads,open("main3.jsonl"))]
        else: from real3 import load; L=[((r["name"],r["cap"],"layout"),r["final"],1) for r in map(json.loads,open("real5.jsonl"))]
        for key,v,seed in L:
            if key in done: continue
            with SafePool(2) as pool:          # a new pool for every case keeps the memory small
                X,site=(E.field(key[2]),key[0]) if kind=="main" else load(key[0])[1:]; S=Light(site,key[1],X); Q=[tuned(S,b,pool) for b in routes(pool,X,key[1],.2*len(X)/12,[1000*seed+1,1000*seed+2])]; q=min((q for q in Q if q is not None),key=lambda q:q.total()); put(key,q.total(),v)
                if q.total()<v: pickle.dump((q.r,q.U,q.T,q.Ac),open("guard_%s_%s_%s.pkl"%tuple(str(k).replace(" ","") for k in key),"wb"))
    else:
        with SafePool(2) as pool:
            import rule5 as R5; from rule import field,lin
            for r in [json.loads(l) for f in ("rule5.jsonl","fixsum.jsonl") for l in open(f)]:
                key=(r["seed"],r["d"],round(r["kappa"],3),r["run"])
                if r["S"]>1.005*r["F"] or key in done: continue
                X=field(r["d"],r["seed"]) if r["seed"]>=0 else 5.+r["d"]*np.array([(i,j) for i in range(20) for j in range(15)],float); R5.FT.setdefault(r["kappa"],lin(r["kappa"])); V=[R5.val(X,b,r["kappa"],r["run"],pool) for b in routes(pool,X,100,10.,(1,2))]; v=R5.best(V); put(key,v[0],r["F"],S=r["S"],S_len=list(R5.turn(X,v[1])))
