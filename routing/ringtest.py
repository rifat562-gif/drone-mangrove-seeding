"""Fixed against moving service points on two rings.  m pairs of points on circles with radii R and R + h (R = 2 V^2/A, h = half the spacing).
The shortest tour goes in and out at every pair.  Going round the inner circle and then round the outer one is a third longer, but it can be flown without turning.
Flight time of both orders with free velocities, for service points that are fixed (kappa = run-in = 0) or move (seeds: kappa 0.94 s, run-in 0.6 s)."""
import json,sys,numpy as np,gen as Q,wnlp as W,wfat2 as F2
from rule import lin
V,A=Q.V,Q.A; R=2*V*V/A; out=open("ringtest.jsonl","w")
def pts(m): s=2*R*np.sin(np.pi/m); h=s/2; t=2*np.pi*np.arange(m)/m; e=np.c_[np.cos(t),np.sin(t)]; p=np.vstack([R*e,(R+h)*e]); return p-p[0],s,h          # base = inner point of pair 0
def L(P,o): z=np.vstack([[0,0],P[o],[0,0]]); return float(np.hypot(*np.diff(z,axis=0).T).sum())
def best(P,o,k,run):
    """best free velocities from several starts"""
    X=P[o]; z=np.vstack([[0,0],X,[0,0]]); t=z[2:]-z[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; b=1e9; ft=lin(k); S=[t*x for x in (4.,2.5,1.2)]
    try: S.append(Q.start_light(P,[list(o)],ft,0.,run)[1][0])
    except Exception as e: print("list start",e)
    for i,U in enumerate(S):
        if i==3: oo,U=Q.start_light(P,[list(o)],ft,0.,run); X=P[oo[0]]; U=U[0]
        ok,u,T,_,_,_=Q.tr((X,U,"ring%g"%k+str(run),ft,0.,run))
        if ok: b=min(b,float(T.sum()+run*len(X)))
    return b
for m in (10,20,40,80):
    P,s,h=pts(m); zig=[m]
    for j in range(1,m): zig+=([m+j,j] if j%2 else [j,m+j])
    ring=list(range(1,m))+list(range(m,2*m))
    for k,run in ((0.,0.),(0.,.6),(.94,.6)):
        a,b=best(P,zig,k,run),best(P,ring,k,run); r=dict(m=m,n=2*m-1,s=s,h=h,kappa=k,run=run,L_short=L(P,zig),L_ring=L(P,ring),short=a,ring=b,ratio=a/b); out.write(json.dumps(r)+"\n"); out.flush(); print({x:round(y,3) for x,y in r.items()},flush=True)
