"""The shortest routes for the fields of rule5.py with the same computing time as the method (60 s on two cores): ten runs of the route solver of 10 s each, free velocities for all ten, the best one counts.
python rule6.py out.jsonl fields d,.. kappa:delta,..          fields: 0,1,2 uniform random, -1 square grid"""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn
import rule5 as R
def points(d,sd): return field(d,sd) if sd>=0 else 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float)
def routes(X,name,pool,cap=100,n=10):
    f="rule6_routes_%s.pkl"%name
    if os.path.exists(f): return pickle.load(open(f,"rb"))
    B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X,cap,10.,s) for s in range(1,n+1)],chunksize=1)]; pickle.dump(B,open(f,"wb")); return B
key=lambda sd,d,k,dl: (sd,round(d,2),round(k,3),round(dl,3))
if __name__=="__main__":
    out,F,DS,KD=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[tuple(eval(y) for y in x.split(":")) for x in sys.argv[4].split(",")]
    done={key(r["seed"],r["d"],r["kappa"],r["run"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for k,_ in KD: R.FT.setdefault(k,lin(k))
    for sd in F:
        for d in DS:
            L=[(k,dl) for k,dl in KD if key(sd,d,k,dl) not in done]
            if not L: continue
            with SafePool(2) as pool:
                X=points(d,sd); t0=time.time(); B=routes(X,"%d_%g"%(sd,d),pool); th=time.time()-t0
                for k,dl in L:
                    t0=time.time(); A=[R.val(X,b,k,dl,pool) for b in B]; v=R.best(A); r=dict(seed=sd,d=d,kappa=k,run=dl,S60=v[0],S60_len=turn(X,v[1]),tries=[None if a is None else round(a[0],3) for a in A],sec=[round(th),round(time.time()-t0)])
                    open(out,"a").write(json.dumps(r)+"\n"); pickle.dump(v,open("rule6_%d_%g_%g_%g.pkl"%(sd,d,k,dl),"wb")); print({x:y for x,y in r.items() if x!="S60_len"},flush=True)
