"""Search over orders and listed velocities for more than 700 targets: the same search as pg3.py with the cost table in half precision (2 bytes per entry)."""
import ctypes as ct,numpy as np,fine as Fn,pg3_half as pg,joint as J,experiments as E
from adaptive import COARSE
_H=ct.CDLL("./libcost_half.so"); d,f,I=Fn.d,Fn.f,Fn.I; _H.tabs.argtypes=[ct.c_int,ct.c_int,d,d,f,f]; _H.tabs(len(Fn._k[0]),len(Fn._k[1]),*Fn._k); _H.build.argtypes=[ct.c_int,ct.c_int,d,d,I,d,ct.c_double,ct.c_double,d,d,np.ctypeslib.ndpointer(np.float16,flags="C"),f,f]
def inst(X,site,cap,V=5.,a=3.,run=.6):
    n=len(X); lam=J.LAM[0] if cap<=30 else J.LAM[1]; off,add,_=Fn.seed_tables(E.SITES[site],lam,J._ft(site)); pose=np.tile(COARSE,(n,1)); D=36; R=X[:,None]-off[pose]; A=R-run*V*Fn.ALLV[pose]; C=np.empty((n,n,D,D),np.float16); st=np.empty((n,D),np.float32); en=st.copy()
    _H.build(n,D,np.ascontiguousarray(R),np.ascontiguousarray(A),np.ascontiguousarray(pose,np.int32),np.ascontiguousarray(add[pose]),V*V/a,V/a,np.zeros(2),np.zeros(2),C,st,en); return pg.Inst(X,C,st,en,cap,900.,180.)
def search(X,site,cap,tl,seed=1):
    I=inst(X,site,cap); s=min(pg.initial_solutions(I).values(),key=lambda z:z[0])[1]; o,b,_,it=pg.ils(I,s,tl,seed=seed,temp0=2.); return [list(map(int,z)) for z in b]
