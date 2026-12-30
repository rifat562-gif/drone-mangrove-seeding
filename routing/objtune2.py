"""Finer tuning of the plain turn penalty for objgrid.py: prices in steps of 0.05 V/A, three runs of 20 s for each (random numbers 1, 2, 3; starts from two shortest routes in turn), on the same three tuning grids per object, which are no test cases.
The price with the least mean flight time is kept.  As in the test cases, the penalty may fall back on the shortest routes of its start (best of the two) if they are better, so min(run, start) counts.
Then the test cases of objgrid.py are run again with the new price if it differs from the old one (same starts, random numbers and time).
python objtune2.py tune object | run object     objects as in objgrid.py   -> objtune2.jsonl, objstart2.jsonl, objpen2.jsonl"""
import sys,os,json,time; os.environ["LAMS"]="0,0"
import numpy as np,gen as Q,turntab as T
from cr_inst import slope
from cornerdata import LS
from safepool import SafePool
from hg import hgs
from rule import turn,lin
from rule6 import routes
from objgrid import OB,DL,SP,rs,val,best,grid
st=lambda a,b: tuple(round(.05*i,2) for i in range(round(a/.05),round(b/.05)+1)); FINE=dict(s25=st(-.2,.2),s100=st(-.2,.2),h10=st(-.35,.05),lin=st(-.35,.05),h20=st(-.45,-.05),h40=st(-.45,-.05)); NR=3
rd=lambda f:[json.loads(l) for l in open(f)] if os.path.exists(f) else []; put=lambda f,r:(open(f,"a").write(json.dumps(r,default=float)+"\n"),print({k:v for k,v in r.items() if k!="runs"},flush=True))
def safe(r,start): return np.array([np.mean([min(x,start) for x in w]) for w in r["runs"]])          # mean over the runs, with the shortest routes as a fallback
def loss(R,S): return np.mean([safe(r,S[r["sp"]])/min(safe(r,S[r["sp"]])) for r in R],0)          # mean over the three grids
def starts(ob,ft,cap):
    """flight time of the better of the two starts on each tuning grid"""
    nx,ny=(14,14) if ob[0]=="s" else (17,17); D={r["sp"]:r["start"] for r in rd("objstart2.jsonl") if r["ob"]==ob}
    for sp in SP:
        if sp in D: continue
        with SafePool(2) as pool: X=grid(nx,ny,sp); B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in (1,2)],chunksize=1)]; D[sp]=float(best([val(X,b,ft,ob,pool) for b in B])[0])
        put("objstart2.jsonl",dict(ob=ob,sp=sp,start=D[sp]))
    return D
if __name__=="__main__":
    m,ob=sys.argv[1:3]; h,cap=OB[ob]; sen=ob[0]=="s"; assert Q.V==(10. if sen else 5.) and Q.A==3.; ft=lin(5/3) if ob=="lin" else Q.ftof(h,5.2,dict(mass=.15,density=1200.))[:3]; PR=FINE[ob]
    if m=="tune":
        nx,ny=(14,14) if sen else (17,17); D={r["sp"] for r in rd("objtune2.jsonl") if r["ob"]==ob}
        for sp in SP:
            if sp in D: continue
            with SafePool(2) as pool:
                t0=time.time(); X=grid(nx,ny,sp); B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in (1,2)],chunksize=1)]; J=[(p,s) for s in range(NR) for p in PR]; Z=pool.map(rs,[(X,B[s%2],T.price(p),cap,20.,s+1) for p,s in J],chunksize=1); A=[val(X,z[1],ft,ob,pool) for z in Z]; t=[None if a is None else a[0] for a in A]; W=[[x for (p,_),x in zip(J,t) if p==q and x is not None] for q in PR]; assert all(len(w)>=2 for w in W)
                put("objtune2.jsonl",dict(ob=ob,sp=sp,nx=nx,ny=ny,price=PR,runs=W,mean=[float(np.mean(w)) for w in W],sec=round(time.time()-t0)))
    else:
        R=[r for r in rd("objtune2.jsonl") if r["ob"]==ob]; assert len(R)==3; S=starts(ob,ft,cap); l=loss(R,S); p=PR[int(np.argmin(l))]; O=[r for r in rd("objgrid.jsonl") if r["ob"]==ob]; D={(r["nx"],r["d"],r["price"]) for r in rd("objpen2.jsonl") if r["ob"]==ob}
        print(ob,"price",p,"before",O[0]["price"],"loss",dict(zip(PR,np.round(100*(l-1),2))),"best for each spacing",{r["sp"]:PR[int(np.argmin(r["mean"]))] for r in R},flush=True)
        for r in O:
            if (r["nx"],r["d"],p) in D: continue
            if p==r["price"]: put("objpen2.jsonl",dict(ob=ob,nx=r["nx"],ny=r["ny"],sp=r["sp"],d=r["d"],F=r["F"],start=r["start"],price=p,P=r["P"],again=0)); continue
            with SafePool(2) as pool:
                t0=time.time(); X=5.+r["d"]*np.array([(i,j) for i in range(r["nx"]) for j in range(r["ny"])],float)
                if ob=="lin": nm="wide_%d_%g"%(r["nx"],r["d"]) if os.path.exists("rule6_routes_wide_%d_%g.pkl"%(r["nx"],r["d"])) else "-1_%g"%r["d"]; B=routes(X,nm,pool)[:2]
                else: B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in (1,2)],chunksize=1)]
                Z=pool.map(rs,[(X,B[i],T.price(p),cap,40.,i+1) for i in range(2)],chunksize=1); v=best([val(X,z[1],ft,ob,pool) for z in Z]); put("objpen2.jsonl",dict(ob=ob,nx=r["nx"],ny=r["ny"],sp=r["sp"],d=r["d"],F=r["F"],start=r["start"],price=p,P=v[0],P_len=turn(X,v[1]),again=1,sec=round(time.time()-t0))); F=min(r["F"],r["start"]); print("   penalty %+.2f%% (before %+.2f%%)"%(100*(min(v[0],r["start"])/F-1),100*(min(r["P"],r["start"])/F-1)),flush=True)
