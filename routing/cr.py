"""The method of the paper.  1) shortest routes by distance (HGS-CVRP), 2) ruin and recreate with leg costs that depend on the corners (price.py), 3) free velocities, also for the routes of step 1, so that the method cannot end behind them; two independent runs, the best plan is kept.
python cr.py out.jsonl B site,cap,seed ...          (environment LEARNED=1: leg costs learned from optimised flights, cornerdata.py, in place of the formula)"""
import sys,os,json,time,pickle,numpy as np,experiments as E,full as Fu,joint as J,cornertab as C,price
from safepool import SafePool
from sj import tuned,Light
from hg import hgs
TAB={}; KAPPA={"Chakaria":.94,"Nijhum Dwip":.92}; RUN=.6          # slope of the offset and run-in (s)
def tab(site,cap):
    """leg costs for the route search"""
    if os.environ.get("LEARNED"): return C.table("seed12.5" if cap<=30 else "seed6.4")
    if site not in TAB: TAB[site]=price.table(KAPPA[site],RUN)
    return TAB[site]
def go(a):
    X,site,cap,th,ti,s=a; d,b=hgs((X,cap,th,s)); b=[list(map(int,z)) for z in b]; K=-(-len(X)//cap); b+=[[] for _ in range(K-len(b))]; I=C.Inst(X,tab(site,cap),5.); c,r,it=I.ils(b,cap,ti,s); return d,I.cost(b),c,r,it,[z for z in b if z]
def plan(X,site,cap,B,seed,pool,rounds=1,S=None,verify=True):
    tab(site,cap); S=S or Light(site,cap,X); t=time.time(); best=None; T=[]; n=len(X); tt=.02*n; G=[]                                     # tt: time to free the velocities of four plans;  G: values of the shortest routes
    for k in range(rounds):
        th=B/12/rounds; ti=max(1.,(B-(time.time()-t))/(rounds-k)-th-tt)
        for d,c0,c,b,it,b0 in pool.map(go,[(X,site,cap,th,ti,1000*seed+2*k+i+1) for i in range(2)],chunksize=1):
            q=tuned(S,b,pool)
            if q is None: continue
            v=q.total(); T.append((round(d,1),round(c0,1),round(c,1),round(float(v),2),it)); best=q if best is None or v<best.total() else best; q=tuned(S,b0,pool)
            if q is not None: v=q.total(); G.append(round(float(v),2)); best=q if v<best.total() else best
    el=time.time()-t
    if not verify: return best,dict(final=float(best.total()),sec=round(el),tries=T,start=G)
    ok,v,f,h=Fu.verify(best,pool); return best,dict(final=float(v),ok=bool(ok),flight=float(f),hits=float(h),k=len(best.r),tries=T,start=G,sec=round(el))
if __name__=="__main__":
    out,B=sys.argv[1],float(sys.argv[2]); done={(r["site"],r["cap"],r["seed"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    with SafePool(2) as pool:
        for a in sys.argv[3:]:
            s,cap,sd=a.split(","); cap,sd=int(cap),int(sd); site={"C":"Chakaria","N":"Nijhum Dwip"}[s]
            if (site,cap,sd) in done: continue
            q,r=plan(E.field(sd),site,cap,B,sd,pool); r=dict(site=site,cap=cap,seed=sd,**r); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump((q.r,q.U,q.T,q.Ac),open("cr_%s_%s_%d_%d.pkl"%(os.path.basename(out)[:-6],s,cap,sd),"wb")); print(r,flush=True)
