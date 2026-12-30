"""Rows baseline on the satellite layouts: is it better to skip rows, so that the turns are wider?  stride 1 = every row in turn, 2 = every second row and the others on the way back, 3 = every third row in three passes.
Free velocities, the better direction of every flight, best of four (rows along x or y, from either side).   python rowskip.py out.jsonl"""
import sys,os,json,time,numpy as np
from safepool import SafePool
from real3 import NAMES,load,state
def rows(Z,cap,stride):
    for ax in (0,1):
        r=np.round((Z[:,1-ax]-Z[:,1-ax].min())/3).astype(int); u=np.unique(r)
        for rev in (1,-1):
            q=list(u[::rev]); L=[]
            for k in range(stride): w=q[k::stride]; L+=w if k%2==0 else w[::-1]
            o=[]
            for k,v in enumerate(L): i=np.flatnonzero(r==v); i=i[np.argsort(Z[i,ax])]; o+=[int(x) for x in (i if k%2==0 else i[::-1])]
            assert len(o)==len(Z)==len(set(o)); yield "%s%+d"%("xy"[ax],rev),[o[k:k+cap] for k in range(0,len(o),cap)]
if __name__=="__main__":
    out=sys.argv[1]; done={(r["name"],r["cap"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for nm in NAMES:
        Z,X,site=load(nm)
        for cap in (100,30):
            if (nm,cap) in done: continue
            t=time.time(); r=dict(name=nm,cap=cap,n=len(X))
            with SafePool(2) as pool:
                for s in (1,2,3): r["skip%d"%(s-1)]=min(float(state(X,b,site,cap,pool).total()) for _,b in rows(Z,cap,s))
            r["sec"]=round(time.time()-t); open(out,"a").write(json.dumps(r)+"\n"); print(r,"skipping one row %+.2f%%, two rows %+.2f%%"%tuple(100*(r[k]/r["skip0"]-1) for k in ("skip1","skip2")),flush=True)
