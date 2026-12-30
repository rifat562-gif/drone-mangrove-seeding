"""When is the shortest order good enough?  Fields of 300 targets, uniform random (0, 1, 2) or on a square grid (-1), tank of 100, linear offset o(u) = kappa u, only flight time counts.
S = shortest routes with free velocities (best of two), C = routes from the search with corner costs (two runs of 40 s), L = search over orders and 36 listed velocities (30 s, kappa = 0 only), all with free velocities.
python rule2.py out.jsonl fields d,.. kappa,.. [seconds]"""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,gen as Q,joint as J,pg3 as pg,cornertab as C
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn,state
from cornerdata import app
def tab(k): return C.table("lin%g"%k)
def rs(a): X,b,T,cap,tl,s=a; I=C.Inst(X,T,5.); return I.ils(b,cap,tl,s)+(I.cost(b),)
if __name__=="__main__":
    out,F,DS,KS=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[float(x) for x in sys.argv[4].split(",")]; tl=float(sys.argv[5]) if len(sys.argv)>5 else 40.; cap=100; done={(r["seed"],r["d"],r["kappa"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    FT={k:lin(k) for k in KS}
    for k in KS: J._F["k%g"%k]=FT[k]
    with SafePool(2) as pool:
        for sd in F:
            for d in DS:
                X=field(d,sd) if sd>=0 else 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float); B=None
                for k in KS:
                    if (sd,d,k) in done: continue
                    t0=time.time(); key="k%g"%k; ft=FT[k]; B=B or [[list(map(int,z)) for z in x[1]] for x in pool.map(hgs,[(X,cap,10.,s) for s in (1,2)],chunksize=1)]; val=lambda q: q.total()-180*len(q.r); T=tab(k)
                    S=min([q for q in (state(X,b,key,cap,pool,ft) for b in B) if q is not None],key=val); Z=pool.map(rs,[(X,B[i%2],T,cap,tl,i+1) for i in range(2)],chunksize=1); A=[state(X,z[1],key,cap,pool,ft) for z in Z]; c=min([q for q in A if q is not None],key=val)
                    r=dict(seed=sd,d=d,kappa=k,radius=25/3/d,agility=k*3/5,S=val(S),S_len=turn(X,S.r),C=val(c),C_len=turn(X,c.r),C_all=[round(val(q),1) for q in A if q is not None],table=[round(z[0],1) for z in Z]); P=dict(S=(S.r,S.U.copy()),C=(c.r,c.U.copy()))
                    if k<.01: I=Q.inst(X,ft,0.,cap); s0=min(pg.initial_solutions(I).values(),key=lambda z:z[0])[1]; o,bl,_,_=pg.ils(I,s0,30.,seed=1,temp0=2.); del I; Lq=state(X,[list(map(int,z)) for z in bl],key,cap,pool,ft); r.update(L=val(Lq),L_len=turn(X,Lq.r)); P["L"]=(Lq.r,Lq.U.copy())
                    r["sec"]=round(time.time()-t0); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump(P,open("rule2_%d_%g_%g.pkl"%(sd,d,k),"wb")); print({x:(round(y,2) if isinstance(y,float) else y) for x,y in r.items()},"S worse than C by %.2f%%"%(100*(r["S"]/r["C"]-1)),flush=True)
