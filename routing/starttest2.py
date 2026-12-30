"""The same question for whole flights: first durations = w x table time + (1-w) x straight-line time at top speed. Same shortest routes and listed starting velocities for all w.  Chakaria, ten fields, both tanks."""
import sys,json,time,numpy as np,joint as J,fine as Fn,polish as P,experiments as E
from safepool import SafePool
from hg import hgs
from sj import Light,route_dp
WS=(0.,.2,.5,.8,1.02)
def one(a):
    import wfat as F,wnlp as W
    X,U0,site,lam=a; ft=J._ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); z=(np.zeros(2),np.zeros(2)); o=[]
    for w in WS:
        W.FAC[1]=w; t=time.time()
        try: v=float(F.solve(X,z,z,U0*.9999,ft,lam,offv,{"max_iter":400})[0])
        except Exception: v=1e9
        o.append((v,time.time()-t))
    return o
if __name__=="__main__":
    with SafePool(2) as pool:
        for sd in range(10):
            X=E.field(sd)
            for cap,(d,b) in zip((30,100),pool.map(hgs,[(X,c,10.,1) for c in (30,100)],chunksize=1)):
                S=Light("Chakaria",cap,X); Q=[]
                for z in b: w=route_dp(X,list(z),S.off,S.add); Q.append((X[w[1]],5*Fn.ALLV[w[2]],"Chakaria",S.lam))
                R=np.array(pool.map(one,Q,chunksize=1)); r=dict(seed=sd,cap=cap,flights=len(b),value=[[round(float(v),3) for v in q] for q in R[:,:,0]],sec=[round(float(s),2) for s in R[:,:,1].sum(0)]); open("starttest2.jsonl","a").write(json.dumps(r)+"\n"); g=R[:,:,0]; print(sd,cap,"failed",(g>1e8).sum(0).tolist(),"sum over flights solved by all",np.round(g[(g<1e8).all(1)].sum(0),1).tolist(),"sec",r["sec"],flush=True)
