"""Fixed points with a look-ahead against the true release points, both with free velocities and the same shortest routes.  python la_cont.py seeds | sweep ;  VV=10 python la_cont.py sensor"""
import sys,json,os,numpy as np,gen as Q,joint as J,experiments as E,pg3 as pg
from safepool import SafePool
from hg import hgs
def three(X,b0,cap,lam,key,ft,pool):
    """true model and look-ahead"""
    r={}; b,H=Q.start_light(X,b0,ft,lam); t=Q.tune(X,b,H,key,ft,lam,pool); 
    if t is None: return None
    r["true"]=t[0]; r["true_time"]=t[1]; g=np.linspace(0,2*np.pi,48,endpoint=False); U=np.array([(s*np.cos(a),s*np.sin(a)) for s in np.linspace(0,Q.V,11) for a in g]); o=Q.offv(ft,U); n=len(U); M=np.zeros((2*n,3)); M[:n,0]=1; M[n:,1]=1; M[:n,2]=U[:,0]; M[n:,2]=U[:,1]; c=np.linalg.lstsq(M,np.r_[o[:,0],o[:,1]],rcond=None)[0]; kap=float(c[2]); r["kappa"]=kap; r["fit_err"]=float(np.hypot(*(np.r_[o[:,0],o[:,1]]-M@c).reshape(2,n)).max())
    f1=Q.const(ft,c[:2]); bb,H=Q.start_light(X,b0,f1,lam,.6+kap); t1=Q.tune(X,bb,H,key+"la",f1,lam,pool,run=.6+kap); r["look"],r["look_time"]=(t1[0],t1[1]) if t1 else (None,None)
    return r
def listed(a):
    X,cap,ft,lam,sec=a; I=Q.inst(X,ft,lam,cap); s=min(pg.initial_solutions(I).values(),key=lambda z:z[0])[1]; o,b,_,_=pg.ils(I,s,sec,seed=1,temp0=2.); b=[list(map(int,z)) for z in b]; del I; import gc; gc.collect(); return float(o),b
if __name__=="__main__":
    with SafePool(2) as pool:
        if sys.argv[1]=="seeds":
            for site in E.SITES:
                ft=J._ft(site)[:3]
                for sd in range(10):
                    R=pool.map(hgs,[(E.field(sd),c,10.,1) for c in (30,100)],chunksize=1)
                    for (cap,lam),(d,b) in zip(((30,11.6),(100,4.85)),R): r=three(E.field(sd),b,cap,lam,site,ft,pool); r.update(site=site,cap=cap,seed=sd); open("la_cont.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
        elif sys.argv[1]=="sensor":                      # second application, VV=10 in the environment
            assert Q.V==10.; q=Q.ftof(30.,5.2,dict(mass=.15,density=1200.)); print("fit error of the offset %.3f m"%q[3]); ft=q[:3]; o=Q.offv(ft,np.array([[10.,0.],[2.,0.]]))
            Xs=[np.random.default_rng(5000+sd).uniform(5,600,(200,2)) for sd in range(6)]; B=pool.map(hgs,[(X,25,10.,1) for X in Xs],chunksize=1); O=pool.map(listed,[(X,25,ft,0.,20.) for X in Xs],chunksize=1)
            for sd,(X,(d,b),(l,bl)) in enumerate(zip(Xs,B,O)):
                r=three(X,b,25,0.,"sensor",ft,pool); bl,H=Q.start_light(X,bl,ft,0.); t=Q.tune(X,bl,H,"sensor",ft,0.,pool); r.update(app="sensor",seed=sd,cap=25,k=len(b),shift=float(np.hypot(*(o[0]-o[1]))),listed_time=t[1] if t else None); open("sensor_cont.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
        else:
            box=dict(mass=.15,density=1200.)
            FT={h:Q.ftof(h,5.2,box)[:3] for h in (.5,2.5,5.,10.,20.,40.)}
            for sd in range(4):
                X=np.random.default_rng(5000+sd).uniform(5,150,(300,2)); R=pool.map(hgs,[(X,c,10.,1) for c in (30,100)],chunksize=1)
                for cap,(d,b) in zip((30,100),R):
                    Z=[]
                    for h in FT: 
                        r=three(X,b,cap,0.,"h%g"%h,FT[h],pool); o=Q.offv(FT[h],np.array([[5.,0.],[1.,0.]])); r.update(h=h,cap=cap,seed=sd,shift=float(np.hypot(*(o[0]-o[1]))),k=len(b)); Z.append(r)
                    for i in range(0,6,2):
                        hs=list(FT)[i:i+2]
                        for h,(o,bl) in zip(hs,pool.map(listed,[(X,cap,FT[h],0.,20.) for h in hs],chunksize=1)): bl,H=Q.start_light(X,bl,FT[h],0.); t=Q.tune(X,bl,H,"h%g"%h,FT[h],0.,pool); r=Z[list(FT).index(h)]; r["listed_time"]=t[1] if t else None; r["listed_score"]=o-180*len(bl)
                    for r in Z: open("sweep_cont.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
