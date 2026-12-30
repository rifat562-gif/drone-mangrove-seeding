"""How irregular do the targets of a planting grid have to be?  Square grids of 300 targets whose targets are shifted at random, uniform in a square of +- s times the spacing, linear offset with kappa = 1 s, run-in 0.6 s, tank of 100, only flight time.
S60 = shortest routes (ten runs of 10 s), F = the method (two runs of 40 s from the first two of these routes, price.py), P = the same search with a plain turn penalty (best price for this offset, turntab.py), all with free velocities.
python shiftgrid.py out.jsonl fields d,.. s,.."""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,price,turntab as T,rule5 as R
from safepool import SafePool
from rule import lin,turn
from rule2 import rs
from rule6 import routes
K,DL=1.,.6
def points(d,s,sd): return 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float)+np.random.default_rng(9000+sd).uniform(-1,1,(300,2))*s*d
if __name__=="__main__":
    out,F,DS,SS=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[float(x) for x in sys.argv[4].split(",")]; done={(r["seed"],r["d"],r["shift"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); R.FT.setdefault(K,lin(K)); TB=dict(F=price.table(K,DL),P=T.tab("lin1",1.))
    for sd in F:
        for d in DS:
            for s in SS:
                if (sd,d,s) in done: continue
                with SafePool(2) as pool:
                    t0=time.time(); X=points(d,s,sd); B=routes(X,"shift_%d_%g_%g"%(sd,d,s),pool); A=[R.val(X,b,K,DL,pool) for b in B]; v=R.best(A); r=dict(seed=sd,d=d,shift=s,kappa=K,run=DL,S60=v[0],S60_len=turn(X,v[1]),tries=[None if a is None else round(a[0],3) for a in A]); o=dict(S60=v)
                    for nm,W in TB.items(): Z=pool.map(rs,[(X,B[i],W,100,40.,i+1) for i in range(2)],chunksize=1); G=[R.val(X,z[1],K,DL,pool) for z in Z]; v=R.best(G); r[nm]=v[0]; r[nm+"_len"]=turn(X,v[1]); r[nm+"_all"]=[round(a[0],1) for a in G if a is not None]; o[nm]=v
                    r["start"]=min(a[0] for a in A[:2] if a is not None); r["sec"]=round(time.time()-t0); open(out,"a").write(json.dumps(r,default=float)+"\n"); pickle.dump(o,open("shift_%d_%g_%g.pkl"%(sd,d,s),"wb")); print({k:v for k,v in r.items() if k!="tries"},flush=True)
