"""Safety test of the smaller cells (and of the main cells tested without boxes): random manoeuvres flown forward, no optimiser. The certified time must never exceed the time flown."""
import sys,numpy as np,ctypes as ct,fine_cells as C,free3 as F
f=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); C.S3.scans.argtypes=[ct.c_int,f,f,I,ct.c_int,I,f,f,f,f]
for small in (0,1):
    l=C.Level(small); l.load(); rng=np.random.default_rng(5+small); tot=bad=0; close=9; nh=F.NH if not small else np.repeat(F.NH,2)*2
    for rep in range(10):
        n=200000; r=np.sqrt(rng.uniform(0,1,n)); r=np.where(rng.random(n)<.4,1.,r)*.99999; g=rng.uniform(0,2*np.pi,n); w0=np.stack([r*np.cos(g),r*np.sin(g)],1); v=w0.copy(); x=np.zeros((n,2)); T=np.zeros(n)
        for ph in range(1+rep%3):
            t=rng.uniform(0,1,n)**2*(1.7 if ph==0 else .8); a=rng.uniform(0,2*np.pi,n); m=np.where(rng.random(n)<.2,0.,1.); A=m[:,None]*np.stack([np.cos(a),np.sin(a)],1); b=(v*A).sum(1); c=(v*v).sum(1)-1; s=np.where(m>0,-b+np.sqrt(np.maximum(b*b-c,0)),1e9); t=np.minimum(t,s); x+=v*t[:,None]+.5*A*(t*t)[:,None]; v=v+A*t[:,None]; T+=t
        ok=np.hypot(*v.T)<=1+1e-6
        def cel(w):
            s=np.hypot(*w.T); b=np.minimum((s*l.NB).astype(int),l.NB-1); an=np.arctan2(w[:,1],w[:,0]); k=2*np.pi/nh[b]
            c=np.round(an/k)*k if not small else (np.floor(an/k)+.5)*k          # centre of the sector
            return b,c
        b0,c0=cel(w0); b1,c1=cel(v); nom=lambda b,c: np.stack([l.NM[b]*np.cos(c),l.NM[b]*np.sin(c)],1); u=2*np.pi/l.HH; k0,k1=(np.round(c/u).astype(int)%l.HH for c in (c0,c1)); d=x-F.KR*(w0-nom(b0,c0))+F.KS*(v-nom(b1,c1)); co,si=np.cos(c0),np.sin(c0); X=co*d[:,0]+si*d[:,1]; Y=-si*d[:,0]+co*d[:,1]; k=(k1-k0)%l.HH; mi=k>l.HH//2; k=np.where(mi,l.HH-k,k); Y=np.where(mi,-Y,Y); ix=l.idx[b0,b1,k]; assert (ix>=0).all()
        o=np.zeros(n,np.float32); a4=lambda z: np.ascontiguousarray(z,np.float32); C.S3.scans(n,l.tb,l.H,l.nt,l.tb.shape[1],np.ascontiguousarray(ix,np.int32),a4(X),a4(Y),np.zeros(n,np.float32),o); D=(T-o)[ok]; tot+=len(D); bad+=int((D<-1e-6).sum()); close=min(close,D.min())
        if rep<3: print(l.name,rep,"closest %.4f"%D.min(),"5%% within %.3f"%np.percentile(D,5),flush=True)
    print(l.name,"manoeuvres",tot,"violations",bad,"closest %.5f"%close,flush=True); del l
