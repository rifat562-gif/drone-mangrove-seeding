"""Check of the exact-route programme on small random problems against plain enumeration (6 targets, two flights of three, 40 cells, each with four children)."""
import sys,numpy as np,ctypes as ct,itertools as it
from math import comb
h=np.ctypeslib.ndpointer(np.uint16,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); L=ct.CDLL(sys.argv[1]); PP=ct.POINTER(ct.c_void_p)
L.coarse.argtypes=[ct.c_int,h,h,h,h,ct.c_uint16,h,PP]; L.coarse.restype=ct.c_double; L.marks.argtypes=[ct.c_int,h,h,h,ct.c_uint32,PP,PP]; L.marks.restype=ct.c_longlong; L.fine.argtypes=[ct.c_int,ct.c_int,I,h,h,h,h,PP,h,ct.POINTER(ct.c_longlong)]; L.fine.restype=ct.c_double
n,K,D=6,3,40; rng=np.random.default_rng(0); bad=0
def brute(C,st,en):
    F={}
    for S in it.combinations(range(n),K):
        b=10**9
        for p in it.permutations(S):
            f=st[p[0]].astype(int)
            for a,c in zip(p,p[1:]): f=(f[:,None]+C[a,c]).min(0)
            b=min(b,int((f+en[p[-1]]).min()))
        F[S]=b
    return min(F[S]+F[tuple(sorted(set(range(n))-set(S)))] for S in F)
for rep in range(60):
    par=np.repeat(np.arange(D),4); ch=np.arange(4*D,dtype=np.int32).reshape(D,4); x=rng.uniform(0,1,(n,2)); d=(1000*np.hypot(*(x[:,None]-x[None]).transpose(2,0,1))).astype(int)
    Cc=(d[:,:,None,None]+rng.integers(0,600,(n,n,D,D))).astype(np.uint16); Cf=(Cc[:,:,par][:,:,:,par]+rng.integers(0,120,(n,n,4*D,4*D))).astype(np.uint16); sc=(500+rng.integers(0,600,(n,D))).astype(np.uint16); ec=(500+rng.integers(0,600,(n,D))).astype(np.uint16); sf=(sc[:,par]+rng.integers(0,120,(n,4*D))).astype(np.uint16); ef=(ec[:,par]+rng.integers(0,120,(n,4*D))).astype(np.uint16)
    for i in range(n): Cc[i,i]=65535; Cf[i,i]=65535
    A=np.ascontiguousarray; best=np.zeros(comb(n,K),np.uint16); keep=(ct.c_void_p*11)(); mk=(ct.c_void_p*11)(); v=L.coarse(D,A(Cc),A(Cc.min(3)),A(sc),A(ec),65535,best,keep); bc=brute(Cc.astype(int),sc,ec); bf=brute(Cf.astype(int),sf,ef); UB=bf+int(rng.integers(1,60)); alive=L.marks(D,A(Cc),A(ec),best,UB,keep,mk); c=ct.c_longlong(0); w=L.fine(D,4*D,A(ch),A(Cf),A(Cf.min(3)),A(sf),A(ef),mk,best,ct.byref(c))
    ok=(v==bc) and (min(w,UB)==bf); bad+=not ok
    if rep<3 or not ok: print("coarse",v,bc,"fine",w,bf,"upper",UB,"alive",alive,"of",D*sum(k*comb(n,k) for k in range(1,K+1)),"ok" if ok else "WRONG")
print("problems 60, wrong",bad)
