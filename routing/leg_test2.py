import ctypes as ct, numpy as np, pickle, time, polish as P
L=ct.CDLL("./libleg2.so"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); L.legs.argtypes=[ct.c_int,d,d,d,ct.c_double,d]
def legs(p,v0,v1,tol=1e-3): p,v0,v1=[np.ascontiguousarray(x,np.float64) for x in(p,v0,v1)]; o=np.zeros(len(p)); L.legs(len(p),p,v0,v1,tol,o); return o
if __name__=="__main__":
    pol=pickle.load(open("pol_Chak_100_0.pkl","rb")); ft=P.fit(5.2); p,a,b,t=[],[],[],[]
    for k in range(3):
        s=pol["pol",k]; U=np.array(s["U"]); R=s["targets"]-np.array([[float(z) for z in P.off_of(ft,u)] for u in U]); A=R-.6*U
        for i in range(1,len(U)): p.append((A[i]-R[i-1])*3/25); a.append(U[i-1]/5*.9999); b.append(U[i]/5*.9999); t.append(s["leg"][i]*.6)
    t=np.array(t); q=time.time(); o=legs(p,a,b); q=time.time()-q; r=o/t-1
    print(len(t),"legs, ms per leg %.2f (2 cores)"%(1000*q/len(t)),"ours vs known flyable time: median %.4f, share more than 1%% slower %.3f, worst %.2f, best %.3f"%(np.median(r),np.mean(r>.01),r.max(),r.min()))
    z=np.load("speed_tables.npz"); rng=np.random.default_rng(0); I=[(rng.integers(12),rng.integers(len(z["r"])),rng.integers(len(z["phi"]))) for _ in range(400)]
    for n0,n1 in((1.,.7),(.7,.4),(1.,1.)):
        T=np.array([z[f"move_{n0}_{n1}"][i] for i in I]); pp=[z["r"][i[1]]*np.array([np.cos(z["phi"][i[2]]),np.sin(z["phi"][i[2]])]) for i in I]; o=legs(pp,[[n0,0]]*400,[[n1*np.cos(i[0]*np.pi/6),n1*np.sin(i[0]*np.pi/6)] for i in I]); m=T>.05; r=o[m]/T[m]-1; print(n0,n1,"vs old table: median %.4f, slower>1%% %.3f, faster>5%% %.3f, max %.3f"%(np.median(r),np.mean(r>.01),np.mean(r<-.05),r.max()))
