"""Route - tune - improve.  1) shortest routes by distance (HGS-CVRP, 10 s, new seed each time), 2) free velocities for that order, keep the best, 3) joint stage from the best plan.
python rti.py out.jsonl mode B site,cap,seed ...    mode: one | restarts | mix"""
import sys,os,json,time,pickle,numpy as np,experiments as E,full as Fu,joint as J
from safepool import SafePool
from sj import tuned,Light
from hg import hgs
SEC=float(os.environ.get("SEC","10"))
def plan(X,site,cap,mode,B,seed,pool,frac=.5,S=None,temp=.3):
    S=S or Light(site,cap,X); t=time.time(); best=None; k=0; T=[]; lim=dict(one=0,restarts=B,mix=B*frac)[mode]
    while True:
        for d,b in pool.map(hgs,[(X,cap,SEC,1000*seed+k+i+1+int(os.environ.get("SHIFT","0"))) for i in range(2 if mode!="one" else 1)],chunksize=1):
            q=tuned(S,b,pool)
            if q is None: continue
            v=q.total(); T.append((round(d,1),round(float(v),2))); best=q if best is None or v<best.total() else best
        k+=2; el=time.time()-t
        if best is not None and el+(el/(k/2))*.5>lim: break
    s0=best.total(); info=None
    if mode=="mix": info=J.run(best,B-(time.time()-t),np.random.default_rng(seed),pool,temp=temp,log=False)[2:4]
    el=time.time()-t; ok,v,f,h=Fu.verify(best,pool); return best,dict(mode=mode,start=float(s0),final=float(v),ok=bool(ok),flight=float(f),hits=float(h),k=len(best.r),tries=T,sec=round(el),info=str(info))
if __name__=="__main__":
    out,modes,B=sys.argv[1],sys.argv[2].split(","),float(sys.argv[3]); done={(r["site"],r["cap"],r["seed"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    with SafePool(2) as pool:
        for a in sys.argv[4:]:
            s,cap,sd=a.split(","); cap,sd=int(cap),int(sd); site={"C":"Chakaria","N":"Nijhum Dwip"}[s]; X=E.field(sd)
            for m in modes:
                if (site,cap,sd,m) in done: continue
                q,r=plan(X,site,cap,m,B,sd,pool); r=dict(site=site,cap=cap,seed=sd,**r); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump((q.r,q.U,q.T,q.Ac),open("rti_%s_%s_%d_%d_%s.pkl"%(os.path.basename(out)[:-6],s,cap,sd,m),"wb")); print({k:v for k,v in r.items() if k!="tries"},len(r["tries"]),flush=True)
