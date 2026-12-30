"""Strong safety test: fly millions of random full-power manoeuvres forward (no optimiser involved), then ask the table for the certified minimum time of that leg. It must never exceed the time actually flown."""
import numpy as np, free3 as F
F.load(); rng=np.random.default_rng(3); tot=bad=0; close=9; H=np.zeros(8,int)
for rep in range(20):
    n=200000; r=np.sqrt(rng.uniform(0,1,n)); r=np.where(rng.random(n)<.4,1.,r)*.99999; g=rng.uniform(0,2*np.pi,n); w0=np.stack([r*np.cos(g),r*np.sin(g)],1); v=w0.copy(); x=np.zeros((n,2)); T=np.zeros(n); ok=np.ones(n,bool)
    for ph in range(1+rep%3):      # 1 to 3 phases: full power in a random direction, or coasting
        t=rng.uniform(0,1,n)**2*(1.9 if ph==0 else .9); a=rng.uniform(0,2*np.pi,n); m=np.where(rng.random(n)<.2,0.,1.); A=m[:,None]*np.stack([np.cos(a),np.sin(a)],1)
        # stop the phase before the speed limit is broken
        b=(v*A).sum(1); c=(v*v).sum(1)-1; s=np.where(m>0,-b+np.sqrt(np.maximum(b*b-c,0)),1e9); t=np.minimum(t,s); x+=v*t[:,None]+.5*A*(t*t)[:,None]; v=v+A*t[:,None]; T+=t
    ok=np.hypot(*v.T)<=1+1e-6; w1=v
    def cel(w):
        s=np.hypot(*w.T); b=np.minimum((s*10).astype(int),9); an=np.arctan2(w[:,1],w[:,0]); nh=F.NH[b]; k=np.round(an/(2*np.pi/nh)).astype(int)%nh; return b,(k*(48//nh))
    b0,h0=cel(w0); b1,h1=cel(w1); nom=lambda b,h: np.stack([F.NM[b]*np.cos(h*np.pi/24),F.NM[b]*np.sin(h*np.pi/24)],1)
    d=x-F.KR*(w0-nom(b0,h0))+F.KS*(w1-nom(b1,h1)); o=np.zeros(n); I=lambda z: np.ascontiguousarray(z,np.int32); F.G.legs(n,I(b0),I(b1),I(h0),I(h1),np.ascontiguousarray(d),o)
    D=(T-o)[ok]; tot+=len(D); bad+=int((D<-1e-6).sum()); close=min(close,D.min()); i=np.argmin(np.where(ok,T-o,9)); print(rep,"closest %.4f"%D.min(),"T %.3f table %.3f speeds %.2f %.2f"%(T[i],o[i],np.hypot(*w0[i]),np.hypot(*w1[i])),"5%% within %.3f"%np.percentile(D,5),flush=True)
print("manoeuvres",tot,"violations",bad,"closest",close)
