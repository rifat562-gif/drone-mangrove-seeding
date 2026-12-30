"""Six new wide planting grids that played no part in the choice of the leg costs: 300 targets, linear offset with kappa = 5/3 s, run-in 0.6 s, tank of 100, only flight time.
20 x 15 targets at 18, 22 and 30 m, and 25 x 12 targets at 15, 20 and 26 m.  The grids were fixed before the first run, and all six are reported.
S60 = shortest routes (ten runs of 10 s), F = the method (two runs of 40 s from the first two of these routes, price.py), P = the same search with a plain turn penalty (best price for this offset, turntab.py), all with free velocities.
python widegrid.py out.jsonl"""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,price,turntab as T,rule5 as R
from safepool import SafePool
from rule import lin,turn
from rule2 import rs
from rule6 import routes
K,DL=5/3,.6; CASES=[(20,15,18.),(20,15,22.),(20,15,30.),(25,12,15.),(25,12,20.),(25,12,26.)]
if __name__=="__main__":
    out=sys.argv[1]; done={(r["nx"],r["ny"],r["d"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); R.FT.setdefault(K,lin(K)); TB=dict(F=price.table(K,DL),P=T.tab("lin%g"%K,1.))
    for nx,ny,d in CASES:
        if (nx,ny,d) in done: continue
        with SafePool(2) as pool:
            t0=time.time(); X=5.+d*np.array([(i,j) for i in range(nx) for j in range(ny)],float); B=routes(X,"wide_%d_%g"%(nx,d),pool); A=[R.val(X,b,K,DL,pool) for b in B]; v=R.best(A); r=dict(nx=nx,ny=ny,d=d,kappa=K,run=DL,S60=v[0],S60_len=turn(X,v[1])); o=dict(S60=v)
            for nm,W in TB.items(): Z=pool.map(rs,[(X,B[i],W,100,40.,i+1) for i in range(2)],chunksize=1); G=[R.val(X,z[1],K,DL,pool) for z in Z]; v=R.best(G); r[nm]=v[0]; r[nm+"_len"]=turn(X,v[1]); r[nm+"_all"]=[round(a[0],1) for a in G if a is not None]; o[nm]=v
            r["start"]=min(a[0] for a in A[:2] if a is not None); r["sec"]=round(time.time()-t0); open(out,"a").write(json.dumps(r,default=float)+"\n"); pickle.dump(o,open("wide_%d_%g.pkl"%(nx,d),"wb")); print(r,"penalty %+.2f%% shortest %+.2f%% behind the method"%tuple(100*(min(r[k],r["start"])/min(r["F"],r["start"])-1) for k in ("P","S60")),flush=True)
