"""What is lost when a planner ignores that the release point moves with the velocity?  The plan is made for fixed points (one offset for all velocities) and flown as planned. On the way the release computer picks, for every target, the moment at which the object would land closest to it with the true offset, even in a turn. Share of targets missed by more than 0.5 m, without any random error.
python ignore2.py seeds | sweep ; VV=10 python ignore2.py sensor"""
import sys,json,numpy as np,gen as Q,joint as J,experiments as E
from safepool import SafePool
from hg import hgs
def path(T,Ac,U,z,run=.6,dt=.01):
    """positions and velocities along one flight, sampled every dt"""
    p=np.zeros(2); v=np.zeros(2); P=[];W=[]; n=len(z); Ac=np.asarray(Ac).reshape(n+1,16,2)
    for k in range(n+1):
        for h,a in [(T[k]/16,Ac[k,q]) for q in range(16)]+([(run,np.zeros(2))] if k<n else []):
            s=np.r_[np.arange(0,h,dt),h][:,None]; P.append(p+v*s+.5*a*s*s); W.append(v+a*s); p=P[-1][-1]; v=W[-1][-1]
    assert np.hypot(*p)<.02 and np.hypot(*v)<.02,(p,v); return np.vstack(P),np.vstack(W)
def miss(X,b,t,ft):
    m=np.zeros(len(X))
    for z,T,Ac in zip(b,t[3],t[4]): P,W=path(T,Ac,t[2],z); L=P+Q.offv(ft,W); m[z]=[np.hypot(*(L-X[i]).T).min() for i in z]
    return m
def one(X,b0,ft,lam,key,pool):
    f2=Q.const(ft,Q.offv(ft,Q.V*Q.Fn.ALLV).mean(0)); r={}
    for nm,f in (("own",ft),("ignored",f2)):
        b,H=Q.start_light(X,b0,f,lam); t=Q.tune(X,b,H,key+nm[:2],f,lam,pool)
        if t is None: return None
        m=miss(X,b,t,ft); r.update({nm+"_time":float(t[1]),nm+"_missed":float((m>.5).mean()),nm+"_missed1":float((m>1.).mean()),nm+"_median":float(np.median(m)),nm+"_mean":float(m.mean()),nm+"_max":float(m.max())})
    return r
def out(r): open("ignore2.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
if __name__=="__main__":
    with SafePool(2) as pool:
        if sys.argv[1]=="seeds":
            for site in E.SITES:
                ft=J._ft(site)[:3]
                for sd in range(10):
                    for (cap,lam),(d,b) in zip(((30,11.6),(100,4.85)),pool.map(hgs,[(E.field(sd),c,10.,1) for c in (30,100)],chunksize=1)): r=one(E.field(sd),b,ft,lam,site,pool); r.update(app="seeds",site=site,cap=cap,seed=sd); out(r)
        elif sys.argv[1]=="sensor":
            assert Q.V==10.; ft=Q.ftof(30.,5.2,dict(mass=.15,density=1200.))[:3]; Xs=[np.random.default_rng(5000+sd).uniform(5,600,(200,2)) for sd in range(6)]
            for sd,(X,(d,b)) in enumerate(zip(Xs,pool.map(hgs,[(X,25,10.,1) for X in Xs],chunksize=1))): r=one(X,b,ft,0.,"sensor",pool); r.update(app="sensor",cap=25,seed=sd); out(r)
        else:
            box=dict(mass=.15,density=1200.); FT={h:Q.ftof(h,5.2,box)[:3] for h in (.5,2.5,5.,10.,20.,40.)}
            for sd in range(4):
                X=np.random.default_rng(5000+sd).uniform(5,150,(300,2))
                for cap,(d,b) in zip((30,100),pool.map(hgs,[(X,c,10.,1) for c in (30,100)],chunksize=1)):
                    for h in FT: o=Q.offv(FT[h],np.array([[5.,0.],[1.,0.]])); r=one(X,b,FT[h],0.,"h%g"%h,pool); r.update(app="height",h=h,cap=cap,seed=sd,shift=float(np.hypot(*(o[0]-o[1])))); out(r)
