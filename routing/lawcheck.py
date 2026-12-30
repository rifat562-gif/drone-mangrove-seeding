"""The price of a corner between long legs: closed form (price.law) against optimised flights.  Two straight legs of length L, full speed at the far ends, one target at the corner.
python lawcheck.py L pieces   -> lawcheck.json   (units: V/A)"""
import sys,json,numpy as np,gen as Q,wnlp as W,wfat2 as F2,price
from cornerdata import lin
V,A=Q.V,Q.A
def extra(phi,k,run,L):
    F2.RUN=run; F2._c.clear(); f=np.radians(phi); e=np.array([np.cos(f),np.sin(f)]); ft=lin(k); l=(np.array([-L,0.]),np.array([V,0.])*.9999); r=(L*e,V*e*.9999); b=1e9; m=np.array([1.,0.])+e; m=m/max(np.hypot(*m),1e-6)
    for s in (.95,.6,.3):
        for d in (m,np.array([1.,0.]),e,np.array([-e[1],e[0]])):
            for fa in (.8,1.02):
                W.FAC[1]=fa
                try: v,u,T,vio,ac=F2.solve(np.zeros((1,2)),l,r,(V*s*d)[None]*.9999,ft,0.,lambda U:Q.offv(ft,U),{"max_iter":400})
                except Exception: continue
                if v<b: b=v; ub=u[0]
    return (b-2*L/V)/(V/A),float(np.hypot(*ub)/V),float(np.degrees(np.arctan2(ub[1],ub[0])))
if __name__=="__main__":
    L,n=float(sys.argv[1]),int(sys.argv[2]); W.N=F2.N=n; R=[]; worst=0
    for d in (0.,.6):
        for k in (0.,1/3,2/3,1.,5/3):
            o=[]
            for p in (30,60,90,120,150): x,s,th=extra(p,k,d,L); y=float(price.long_leg(np.radians(p),k*A/V,d*A/V)); R.append(dict(k=k*A/V,dl=d*A/V,phi=p,num=x,law=y,speed=s,turned=th)); o.append("%6.3f (%6.3f) v%.2f %3.0f"%(x,y,s,th)); worst=max(worst,abs(x-y))
            print("kA/V %.1f dA/V %.2f"%(k*A/V,d*A/V)," | ".join(o),flush=True)
    print("largest difference",worst); json.dump(R,open("lawcheck.json","w"))
