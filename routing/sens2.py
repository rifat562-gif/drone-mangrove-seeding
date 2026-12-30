"""Other speed and acceleration limits with the final method (one shortest route, 10 s, then free velocities) against a stopping drone planned with the same solver.  VV=8 AA=3 python sens2.py"""
import json,numpy as np,gen as Q,experiments as E,seeding_sim as S
from safepool import SafePool
from hg import hgs
from stop_hgs import stop
def P_(v): S.STRATEGIES["q"]=dict(h=5.,cruise=5.,v_rel=float(v),comp=True,stop=v==0); return S.hit_probability("q",E.SITES["Chakaria"],E.PAY["mass"],E.base_cfg(n_drops=60000),np.random.default_rng(1))[0]
def st(a): X,cap,V,A=a; return stop(X,cap,10.,1,V,A)
if __name__=="__main__":
    vs=np.linspace(0,Q.V,11); pc=np.linalg.lstsq(np.stack([vs**0,vs**2,vs**4],1),np.array([P_(v) for v in vs]),rcond=None)[0]; ft=Q.ftof(5.,E.SITES["Chakaria"],E.PAY,pc); print("fit error of the offset",ft[3]); ft=ft[:3]
    with SafePool(2) as pool:
        for sd in range(4):
            X=E.field(sd); R=pool.map(hgs,[(X,c,10.,1) for c in (30,100)],chunksize=1); T=pool.map(st,[(X,c,Q.V,Q.A) for c in (30,100)],chunksize=1)
            for (cap,lam),(d,b),(fs,ks) in zip(((30,11.6),(100,4.85)),R,T):
                I=Q.inst(X,ft,lam,cap); b,H=Q.start(I,b); t=Q.tune(X,b,H,"s",ft,lam,pool); s2=(t[2]**2).sum(1); hit=float((pc[0]+pc[1]*s2+pc[2]*s2*s2).sum()); job=t[1]+180*len(b); js=fs+1.8*300+180*ks; r=dict(V=Q.V,a=Q.A,cap=cap,seed=sd,job=job,hits=hit,stop=js,gain=hit/job/(300*pc[0]/js)); open("sens2.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
