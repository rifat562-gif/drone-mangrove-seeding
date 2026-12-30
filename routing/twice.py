"""Every flight of the plans of the method is solved a second time to a tight tolerance.  How often is the second solution clearly worse (by more than 0.5 s of the objective) or not flyable?
python twice.py -> twice.json      (random fields, satellite layouts, fields of other sizes)"""
import json,glob,pickle,time,numpy as np,full as Fu,joint as J,experiments as E
from safepool import SafePool
from real3 import NAMES,load
from size_final import field
def one(a):
    """objective of the second solution minus that of the stored plan, and whether the second one passes the checks"""
    import wnlp as W
    X,U,T,Ac,site,lam=a; ft=J._ft(site); c=lambda t,u: float(np.sum(t)+.6*len(X)-lam*(lambda s:(ft[2][0]+ft[2][1]*s+ft[2][2]*s*s).sum())((np.asarray(u)**2).sum(1)))
    u,t,ac=W.full(X,U,T,Ac,ft,lam)[:3]; q=Fu.Rp.replay(dict(leg=t,acc=ac),X,E.SITES[site]); return c(t,u)-c(T,U),bool(q["amax"]<3.003 and q["vmax"]<5.005 and q["miss"]<.02 and q["home"]<.02 and q["vend"]<.02),{k:float(v) for k,v in q.items()}
if __name__=="__main__":
    Q=[]
    for f in sorted(glob.glob("cr_main3_?_*.pkl")): s,c,sd=f[9:-4].split("_"); Q.append((f,E.field(int(sd)),{"C":"Chakaria","N":"Nijhum Dwip"}[s],int(c)))
    for nm in NAMES:
        Z,X,site=load(nm)
        for c in (30,100): Q.append(("real_%s_%d_corner.pkl"%(nm,c),X,site,c))
    for f in sorted(glob.glob("size4_*.pkl")): n,c,sd=map(int,f[6:-4].split("_")); Q.append((f,field(n,sd),"Chakaria",c))
    A=[]; FN=[]
    for f,X,site,c in Q:
        r,U,T,Ac=pickle.load(open(f,"rb")); FN+=[(f,k) for k in range(len(r))]; A+=[(X[z],U[z],T[k],Ac[k],site,12.5 if c<=30 else 6.4) for k,z in enumerate(r)]
    print(len(Q),"plans",len(A),"flights",flush=True); t=time.time()
    with SafePool(2) as pool: R=pool.map(one,A,chunksize=8)
    d=np.array([x[0] for x in R]); k=np.array([x[1] for x in R]); o=dict(plans=len(Q),flights=len(A),worse=int((k&(d>.5)).sum()),not_ok=int((~k).sum()),better=int((k&(d<-.5)).sum()),largest=sorted(float(x) for x in d[k])[-5:],smallest=sorted(float(x) for x in d[k])[:5]); o["failed"]=[(*FN[i],float(R[i][0]),R[i][2]) for i in np.flatnonzero(~k)]; o["worse_flights"]=[(*FN[i],float(R[i][0])) for i in np.flatnonzero(k&(d>.5))]; json.dump(o,open("twice.json","w"),indent=1); print(o,round(time.time()-t),"s")
