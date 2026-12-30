"""Size test with the final planner: total time n seconds (300 seeds -> 300 s, as in the main test), single searches n/25 s up to 300 seeds, n^2/7500 s above (33 s for 500, 133 s for 1000): with n/25 the starts were too short, see size_final_shortstarts.jsonl. Same fields and same stop-and-drop plans as size.jsonl."""
import json,os,time,numpy as np,joint as J,full as Fu,experiments as E,pickle
from safepool import SafePool
def field(n,sd): return np.random.default_rng(9000+sd*17+n).uniform(5,150*(n/300)**.5,(n,2))
if __name__=="__main__":
    O={(r["n"],r["cap"],r["seed"]):r for r in map(json.loads,open("size.jsonl"))}; fn="size_final.jsonl"; done={(r["n"],r["cap"],r["seed"]) for r in map(json.loads,open(fn))} if os.path.exists(fn) else set(); site="Chakaria"
    with SafePool(2) as pool:
        for n in (50,100,200,300,500,1000):
            for sd in range(3):
                for cap in (30,100):
                    if n<cap or (n,cap,sd) in done: continue
                    X=field(n,sd); t=time.time(); S=Fu.Start(site,cap,X); tb=time.time()-t; t=time.time(); best=None; k=0; B=float(n); one=None
                    while True:
                        q=S.go(sd*100+k,max(n/25,n*n/7500),pool); k+=1
                        if q is not None: one=one or q.total(); best=q if best is None or q.total()<best.total() else best
                        el=time.time()-t
                        if best is not None and el+(el/k)*.5>B/3: break
                    del S; s0=best.total(); info=J.run(best,B-(time.time()-t),np.random.default_rng(sd),pool,temp=.3,log=False)[2:4]; el=time.time()-t; ok,v,f,h=Fu.verify(best,pool); o=O[n,cap,sd]; ph=3600*h/(f+180*len(best.r))
                    z=dict(n=n,cap=cap,seed=sd,ok=ok,first=one,start=s0,final=v,flight=f,hits=h,k=len(best.r),ph=ph,ph_stop=o["ph_stop"],gain=ph/o["ph_stop"],gain_before=o["gain"],before=o["tuned"],setup=tb,sec=el,starts=k,info=str(info),stuck=pool.stuck); open(fn,"a").write(json.dumps(z,default=float)+"\n"); print({a:(round(float(b),3) if isinstance(b,(float,np.floating)) else b) for a,b in z.items()},flush=True); pickle.dump((best.r,best.U,best.T,best.Ac),open("size_%d_%d_%d.pkl"%(n,cap,sd),"wb"))
