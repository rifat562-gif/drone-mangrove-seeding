"""When is the shortest order good enough?  Uniform random fields of 300 targets, tank of 100, linear offset o(u) = kappa u, only flight time counts.
Two numbers without units: turning radius at full speed / spacing, V^2/(A d), and kappa A / V.
For every case: S = shortest routes with free velocities (best of two), L = search over orders and listed velocities (30 s) with free velocities, SJ and LJ = the same after 45 s of joint improvement.
python rule.py out.jsonl fields d,.. kappa,.."""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,gen as Q,joint as J,pg3 as pg,fine as Fn
from adaptive import COARSE
from safepool import SafePool
from hg import hgs
def lin(k): co=np.zeros((len(Q.EX),2)); co[Q.EX.index((1,0))]=(k,0.); co[Q.EX.index((0,1))]=(0.,k); return Q.EX,co,np.array([1.,0.,0.])
def field(d,sd,n=300): L=d*n**.5; return 5+np.random.default_rng(7000+sd).uniform(0,1,(n,2))*L
def turn(X,b):
    """length of the routes and mean angle between the way in and the way out at a target (degrees)"""
    s=0.; a=[]
    for z in b: p=np.vstack([[0,0],X[z],[0,0]]); v=np.diff(p,axis=0); l=np.hypot(*v.T); s+=l.sum(); u=v/np.maximum(l,1e-9)[:,None]; a+=list(np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1))))
    return float(s),float(np.mean(a))
def state(X,b,key,cap,pool,ft):
    b,H=Q.start_light(X,b,ft,0.); t=Q.tune(X,b,H,key,ft,0.,pool); return None if t is None else J.State(X,b,t[2],key,cap,t[3],t[4])
if __name__=="__main__":
    out,F,DS,KS=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[float(x) for x in sys.argv[4].split(",")]; cap=100; done={(r["seed"],r["d"],r["kappa"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    FT={k:lin(k) for k in KS}
    for k in KS: J._F["k%g"%k]=FT[k]
    with SafePool(2) as pool:
        for sd in F:
            for d in DS:
                X=field(d,sd); B=None
                for k in KS:
                    if (sd,d,k) in done: continue
                    t0=time.time(); key="k%g"%k; ft=FT[k]; B=B or pool.map(hgs,[(X,cap,10.,s) for s in (1,2)],chunksize=1); val=lambda q: q.total()-180*len(q.r)
                    S=min([q for q in (state(X,b,key,cap,pool,ft) for _,b in B) if q is not None],key=val); r=dict(seed=sd,d=d,kappa=k,radius=25/3/d,agility=k*3/5,S=val(S),S_len=turn(X,S.r),k_S=len(S.r)); P=dict(S=(S.r,S.U.copy())); W=[("SJ",S)]
                    if k*3/5<.5:                                               # with more movement the listed search is far behind (rule_try.jsonl)
                        I=Q.inst(X,ft,0.,cap); s0=min(pg.initial_solutions(I).values(),key=lambda z:z[0])[1]; o,bl,_,_=pg.ils(I,s0,30.,seed=1,temp0=2.); bl=[list(map(int,z)) for z in bl]; del I; Lq=state(X,bl,key,cap,pool,ft); r.update(L=val(Lq),L_len=turn(X,Lq.r),k_L=len(Lq.r)); P["L"]=(Lq.r,Lq.U.copy()); W.append(("LJ",Lq))
                    for nm,q in W: J.run(q,45.,np.random.default_rng(sd),pool,temp=.3,log=False); r[nm]=val(q); r[nm+"_len"]=turn(X,q.r); P[nm]=(q.r,q.U.copy())
                    r["sec"]=round(time.time()-t0); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump(P,open("rule_%d_%g_%g.pkl"%(sd,d,k),"wb")); print({x:(round(y,2) if isinstance(y,float) else y) for x,y in r.items() if not x.endswith("_len")},"S vs best %+.2f%%"%(100*(r["S"]/min(r[y] for y in ("S","L","SJ","LJ") if y in r)-1)),flush=True)
