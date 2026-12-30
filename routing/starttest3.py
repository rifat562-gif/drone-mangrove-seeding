"""Does the result of the velocity step depend on the velocities it starts from?  Whole flights, same shortest routes and direction; starts: best listed velocities (as in the method), along the route at 5 m/s, along the route at 2 m/s, random velocities.  Chakaria, ten fields, both tanks."""
import sys,json,time,numpy as np,joint as J,fine as Fn,polish as P,experiments as E
from safepool import SafePool
from hg import hgs
from sj import Light,route_dp
NM=("listed","along5","along2","random","random2")
def one(a):
    import wfat as F,wnlp as W
    X,U0,site,lam,sd=a; ft=J._ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); z=(np.zeros(2),np.zeros(2)); o=[]; p=np.vstack([z[0],X,z[0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; rng=np.random.default_rng(sd)
    def rnd(): s=5*np.sqrt(rng.uniform(0,1,len(X)))*.99; g=rng.uniform(0,2*np.pi,len(X)); return np.stack([s*np.cos(g),s*np.sin(g)],1)
    for U in (U0*.9999,t*4.99,t*2.,rnd(),rnd()):
        t0=time.time(); v=1e9
        for w in (.8,1.02,.2):
            W.FAC[1]=w
            try: v=float(F.solve(X,z,z,U,ft,lam,offv,{"max_iter":400})[0])
            except Exception: v=1e9
            if v<1e8: break
        o.append((v,time.time()-t0))
    return o
if __name__=="__main__":
    with SafePool(2) as pool:
        for sd in range(10):
            X=E.field(sd)
            for cap,(d,b) in zip((30,100),pool.map(hgs,[(X,c,10.,1) for c in (30,100)],chunksize=1)):
                S=Light("Chakaria",cap,X); Q=[]
                for k,z in enumerate(b): w=route_dp(X,list(z),S.off,S.add); Q.append((X[w[1]],5*Fn.ALLV[w[2]],"Chakaria",S.lam,1000*sd+k))
                R=np.array(pool.map(one,Q,chunksize=1)); g=R[:,:,0]; r=dict(seed=sd,cap=cap,flights=len(b),value=[[round(float(v),3) for v in q] for q in g],sec=[round(float(s),2) for s in R[:,:,1].sum(0)]); open("starttest3.jsonl","a").write(json.dumps(r)+"\n"); ok=(g<1e8).all(1); print(sd,cap,"failed",(g>1e8).sum(0).tolist(),"flights solved by all",int(ok.sum()),"sums",np.round(g[ok].sum(0),2).tolist(),"best",round(float(g[ok].min(1).sum()),2),"sec",r["sec"],flush=True)
