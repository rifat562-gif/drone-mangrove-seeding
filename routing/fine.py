import sys; sys.path.insert(0,"..")
import ctypes as ct, numpy as np, seeding_sim as S, experiments as E
z=np.load("./fine_table.npz"); SP=z["sp"]; H=24; _L=ct.CDLL("./libcost.so"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); f=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C")
_k=[z["r"].astype(float),z["phi"].astype(float),np.ascontiguousarray(z["mv"]),np.ascontiguousarray(z["rs"])]; _L.tabs.argtypes=[ct.c_int,ct.c_int,d,d,f,f]; _L.tabs(len(_k[0]),len(_k[1]),*_k)
_L.build.argtypes=[ct.c_int,ct.c_int,d,d,I,d,ct.c_double,ct.c_double,d,d,f,f,f]
ALLV=np.array([[s*np.cos(2*np.pi*h/H),s*np.sin(2*np.pi*h/H)] for s in SP for h in range(H)])     # 120 lattice velocities (unit max)
def build(X,pose,off,add,V=5.,a=3.,run=.6,ps=(0,0),pe=(0,0)):
    """X targets, pose [n,D] lattice ids, off [120,2] landing offsets, add [120] arrival extras (s)"""
    n,D=pose.shape; R=X[:,None]-off[pose]; A=R-run*V*ALLV[pose]; C=np.empty((n,n,D,D),np.float32); st=np.empty((n,D),np.float32); en=st.copy()
    _L.build(n,D,np.ascontiguousarray(R),np.ascontiguousarray(A),np.ascontiguousarray(pose,np.int32),np.ascontiguousarray(add[pose]),V*V/a,V/a,np.array(ps,float),np.array(pe,float),C,st,en); return C,st,en
def seed_tables(u10,lam,ft):
    import polish as P
    c=dict(E.base_cfg(),ball_density=E.PAY["density"]); off=np.array([S.fall_offsets(5.,5*np.hypot(*v),np.array([np.arctan2(v[1],v[0])]),np.zeros(1),u10,np.zeros((1,2)),mass=E.PAY["mass"],cfg=c)[0] for v in ALLV]); p0=float(P.p_of(ft,(0.,0.))); add=np.array([.6+lam*(p0-float(P.p_of(ft,5*v))) for v in ALLV]); return off,add,p0
