"""run from the folder routing: python dvop/rest10.py 10 1.45 120 0 3000
Tsiligirides set 2, 10 s and 15 s, limits on the norm (3 m/s, 1.5 m/s2), vehicle AT REST at start and finish. Smallest tuned time for every reward level: all subsets whose listed time is within a margin are fine-tuned."""
import sys,os; sys.path[:0]=['.','..']
sys.argv=['x','10']+sys.argv[1:]
import ctypes as ct,numpy as np,fine as Fn,multiprocessing as mp,time
import op_guided3 as G
f=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); L=ct.CDLL("dvop/libop3.so"); L.op3.argtypes=[ct.c_int,ct.c_int,f,f,f,ct.c_float,f,I,I,ct.c_longlong]
T,mar,rmin,free=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); G.FREE0=G.FREE1=bool(free); n=G.n; LV=np.array([0]+[sp*24+2*h for sp in (1,2,3,4) for h in range(12)][:47]); LV=np.array([sp*24+2*h for sp in (0,1,2,4) for h in range(12)]); D=len(LV); pose=np.tile(LV,(n,1))
def job(a): return G.tune(list(a[0]),a[1])[0]
if __name__=="__main__":
    t=time.time(); C,st,en=Fn.build(G.X,pose,np.zeros((120,2)),np.zeros(120),G.V,G.a,0.,G.ps,G.pe)
    if free: Y=np.vstack([G.X,G.ps,G.pe]); C2=Fn.build(Y,np.tile(LV,(n+2,1)),np.zeros((120,2)),np.zeros(120),G.V,G.a,0.,G.ps,G.pe)[0]; st=np.ascontiguousarray(C2[n,:n].min(1)); en=np.ascontiguousarray(C2[:n,n+1].min(2)); del C2
    best=np.zeros(1<<n,np.float32); s=np.zeros(n,np.int32); h=s.copy(); L.op3(n,D,C,st,en,T*mar,best,s,h,-1); best[0]=1e30; c=np.flatnonzero((best<=T*mar)&(G.R>=rmin)); print("subsets",len(c),round(time.time()-t),"s; listed best reward within T:",G.R[best<=T].max(),flush=True); J=[]
    c=c[np.argsort(best[c])][:int(sys.argv[6])]
    for S in c: k=bin(int(S)).count("1"); L.op3(n,D,C,st,en,T*mar,best,s,h,int(S)); J.append((s[:k].copy(),G.V*Fn.ALLV[LV[h[:k]]]))
    with mp.Pool(2) as p: r=np.array(p.map(job,J,chunksize=8))
    for v in sorted(set(G.R[c]))[::-1]: q=r[G.R[c]==v]; print("reward",int(v),"subsets",len(q),"smallest time %.3f"%q.min(),"listed %.3f"%best[c][G.R[c]==v].min(),flush=True)
    print(round(time.time()-t),"s")
