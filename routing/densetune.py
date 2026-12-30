"""Does a plain turn penalty with a tuned price catch up with the formula on the 18 dense random fields whose points hardly move (spacing 3 or 5.2 m; fixed points without a run-in, and kappa = 0 and 1/3 s with a run-in of 0.6 s)?
The price is chosen for each of the three offsets on two new random fields per spacing (fields 40 and 41), and then used for the 18 cases of rule5.py with the same time and random numbers as before.
python densetune.py tune | run      -> densetune.jsonl, densegrid.jsonl"""
import sys,os,json,time; os.environ.setdefault("LAMS","0,0")
import numpy as np,turntab as T,rule5 as R
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn
from rule2 import rs
KD=((0.,0.),(0.,.6),(1/3,.6)); DS=(3.,5.2); PR=(.35,.5,.65,.8,1.,1.3)
rd=lambda f:[json.loads(l) for l in open(f)] if os.path.exists(f) else []; put=lambda f,r:(open(f,"a").write(json.dumps(r,default=float)+"\n"),print(r,flush=True))
if __name__=="__main__":
    for k,_ in KD: R.FT.setdefault(k,lin(k))
    if sys.argv[1]=="tune":
        D={(r["seed"],r["d"],round(r["kappa"],3),r["run"]) for r in rd("densetune.jsonl")}
        for sd in (40,41):
            for d in DS:
                with SafePool(2) as pool:
                    X=field(d,sd); B=None
                    for k,dl in KD:
                        if (sd,d,round(k,3),dl) in D: continue
                        t0=time.time(); B=B or [[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X,100,10.,s) for s in (1,2)],chunksize=1)]; Z=pool.map(rs,[(X,B[0],T.price(p),100,20.,1) for p in PR],chunksize=1); A=[R.val(X,z[1],k,dl,pool) for z in Z]; put("densetune.jsonl",dict(seed=sd,d=d,kappa=k,run=dl,price=PR,time=[None if a is None else a[0] for a in A],sec=round(time.time()-t0)))
    else:
        W={}; N=rd("densetune.jsonl"); assert len(N)==12
        for k,dl in KD: q=[r for r in N if abs(r["kappa"]-k)<1e-3 and r["run"]==dl]; l=[np.mean([r["time"][i]/min(r["time"]) for r in q]) for i in range(len(PR))]; W[k,dl]=PR[int(np.argmin(l))]; print(k,dl,"price",W[k,dl],[round(100*(x-1),2) for x in l],flush=True)
        F={(r["seed"],r["d"],round(r["kappa"],3),r["run"]):r["F"] for r in rd("rule5.jsonl")}; D={(r["seed"],r["d"],round(r["kappa"],3),r["run"]) for r in rd("densegrid.jsonl")}
        for sd in (0,1,2):
            for d in DS:
                with SafePool(2) as pool:
                    X=field(d,sd); B=None
                    for k,dl in KD:
                        q=(sd,d,round(k,3),dl)
                        if q in D: continue
                        t0=time.time(); B=B or [[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X,100,10.,s) for s in (1,2)],chunksize=1)]; Z=pool.map(rs,[(X,B[i],T.price(W[k,dl]),100,40.,i+1) for i in range(2)],chunksize=1); v=R.best([R.val(X,z[1],k,dl,pool) for z in Z]); put("densegrid.jsonl",dict(seed=sd,d=d,kappa=k,run=dl,price=W[k,dl],F=F[q],P=v[0],P_len=turn(X,v[1]),sec=round(time.time()-t0))); print("   penalty %+.2f%%"%(100*(v[0]/F[q]-1)),flush=True)
