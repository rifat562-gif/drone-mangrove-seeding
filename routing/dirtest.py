"""Does the direction in which a flight is flown matter?  Every flight of the plans for the random fields is solved in both directions with free velocities.
python dirtest.py out.jsonl fields caps kind        kind: cr (corner search) or rti (shortest routes)"""
import sys,json,os,pickle,numpy as np,joint as J,gen as Q,experiments as E
from safepool import SafePool
from sj import route_dp
P={"cr":"cr_main3_%s_%d_%d.pkl","rti":"rti_main_%s_%d_%d_restarts.pkl"}
def one(a):
    """best objective of a flight in the given direction: from the listed velocities of this direction and from 80% of full speed along the route"""
    X,site,lam=a; ft=J._ft(site); p=np.vstack([[0,0],X,[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; b=(1e9,0.)
    for U0 in (t*.8*Q.V,t*.4*Q.V):
        ok,u,T,_,_,_=Q.tr((X,U0,"d"+site,ft,lam,.6))
        if ok: c=float(T.sum()+.6*len(X)+Q.pen(ft,lam,u).sum()); b=min(b,(c,float(T.sum()+.6*len(X))))
    return b
if __name__=="__main__":
    out,F,CS,kind=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[int(x) for x in sys.argv[3].split(",")],sys.argv[4]; site="Chakaria"
    with SafePool(2) as pool:
        for sd in F:
            for cap in CS:
                X=E.field(sd); b,U,T,A=pickle.load(open(P[kind]%(site[0],cap,sd),"rb")); lam=12.5 if cap<=30 else 6.4; r=pool.map(one,[(X[np.asarray(z)[::s]],site,lam) for z in b for s in (1,-1)],chunksize=1); c=np.array([x[0] for x in r]).reshape(-1,2); f=np.array([x[1] for x in r]).reshape(-1,2)
                open(out,"a").write(json.dumps(dict(seed=sd,cap=cap,kind=kind,as_flown=c[:,0].tolist(),reverse=c[:,1].tolist(),t_as_flown=f[:,0].tolist(),t_reverse=f[:,1].tolist()))+"\n"); d=abs(c[:,0]-c[:,1])/c.min(1); print(sd,cap,"mean difference %.2f%%, largest %.2f%%, reverse better in %d of %d"%(100*d.mean(),100*d.max(),(c[:,1]<c[:,0]-1e-3).sum(),len(c)),flush=True)
