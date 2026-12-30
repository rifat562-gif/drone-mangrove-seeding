"""Fine-tuning of a short window: free velocities at m seeds, fixed states at both ends. Prebuilt solver per m."""
import casadi as ca,numpy as np,ctypes as ct,leg_test2 as LT
N=16; SL=LT.L; dd=LT.d; SL.leg_time.restype=ct.c_double; SL.leg_time.argtypes=[dd,dd,dd,ct.c_double]; SL.accel.argtypes=[ct.c_double,dd,dd,dd,dd]
import os
V,A=float(os.environ.get("VV","5")),float(os.environ.get("AA","3")); LL,Tu=V*V/A,V/A
def guess(d,v0,v1):
    d,v0,v1=(np.ascontiguousarray(z,np.float64) for z in (d/LL,v0/V*.9999,v1/V*.9999)); T=SL.leg_time(d,v0,v1,1e-3)*1.002+1e-3; a=np.zeros(2*N); SL.accel(T,d,v0,v1,a); return T*Tu,a.reshape(N,2)*A
_G=None; FAC=[0,1.02]
def _tab():
    global _G
    import fine as Fn; G=ct.CDLL("./libdp.so"); d,f=Fn.d,Fn.f; G.tabs.argtypes=[ct.c_int,ct.c_int,d,d,f,f]; G.tabs(len(Fn._k[0]),len(Fn._k[1]),*Fn._k); G.tq.argtypes=[ct.c_double]*2+[ct.c_int]*2; G.tq.restype=ct.c_double; _G=(G,Fn.ALLV)
def qguess(d,v0,v1):
    """quick start: time from the table at the nearest listed velocities, then the smoothest acceleration for it"""
    if _G is None: _tab()
    G,A_=_G; n=lambda v: -1 if abs(v[0])+abs(v[1])<1e-6 else int(np.argmin(((v/V-A_)**2).sum(1))); d,v0,v1=np.ascontiguousarray(d/LL,np.float64),np.asarray(v0,float),np.asarray(v1,float); T=FAC[1]*G.tq(d[0],d[1],n(v0),n(v1))+(1-FAC[1])*(np.hypot(*d)+.02)+3e-3; a=np.zeros(2*N); SL.accel(T,d,np.ascontiguousarray(v0/V*.9999),np.ascontiguousarray(v1/V*.9999),a); return T*Tu,np.clip(np.nan_to_num(a),-1.5,1.5).reshape(N,2)*A
_c={}
def build(m,ft,opts={}):
    """variables: U(2,m), and per leg T, acc(2,N). parameters: targets(2,m), left release point+velocity, right run-in start+velocity, lam"""
    ex,co,pc=ft[0],ft[1],ft[2]; U=ca.SX.sym("U",2,m); T=ca.SX.sym("T",m+1); W=[ca.SX.sym("a%d"%k,2,N) for k in range(m+1)]; X=ca.SX.sym("X",2,m); l=ca.SX.sym("l",4); r=ca.SX.sym("r",4); lam=ca.SX.sym("lam")
    def off(u): b=[u[0]**i*u[1]**j for i,j in ex]; return ca.vertcat(sum(co[k,0]*b[k] for k in range(len(ex))),sum(co[k,1]*b[k] for k in range(len(ex))))
    g=[];lo=[];hi=[];J=0; R=[X[:,k]-off(U[:,k]) for k in range(m)]
    for k in range(m+1):
        p=l[:2] if k==0 else R[k-1]; v=l[2:] if k==0 else U[:,k-1]; pe=r[:2] if k==m else R[k]-.6*U[:,k]; ve=r[2:] if k==m else U[:,k]; h=T[k]/N
        for s in range(N):
            a=W[k][:,s]; p=p+h*v+.5*h*h*a; v=v+h*a; g+=[a[0]**2+a[1]**2]; lo+=[-1]; hi+=[A*A]
            if s<N-1: g+=[v[0]**2+v[1]**2]; lo+=[-1]; hi+=[V*V]
        g+=[p[0]-pe[0],p[1]-pe[1],v[0]-ve[0],v[1]-ve[1]]; lo+=[0]*4; hi+=[0]*4; J=J+T[k]
        if k<m: s2=U[0,k]**2+U[1,k]**2; J=J+.6+lam*(-pc[1]*s2-pc[2]*s2*s2); g+=[s2]; lo+=[-1]; hi+=[V*V]
    z=ca.vertcat(ca.vec(U),T,*[ca.vec(w) for w in W]); lbx=np.full(z.shape[0],-np.inf); lbx[2*m:3*m+1]=.02
    S=ca.nlpsol("s%d"%m,"ipopt",dict(x=z,f=J,g=ca.vertcat(*g),p=ca.vertcat(ca.vec(X),l,r,lam)),dict(print_time=False,ipopt=dict(print_level=0,sb="yes",max_iter=60,tol=1e-4,acceptable_tol=1e-3,acceptable_iter=4,mu_strategy="adaptive") | opts)); return S,np.array(lo,float),np.array(hi,float),lbx
def solve(X,l,r,U0,ft,lam,offv):
    """X (m,2); l,r = (point, velocity); returns cost of the window (time incl. run-ins + hit penalty) and velocities, or 1e9"""
    m=len(X); key=(m,id(ft))
    if key not in _c: _c[key]=build(m,ft)
    S,lo,hi,lbx=_c[key]; R=X-offv(U0); pts=[(l[0],l[1])]+list(zip(R,U0)); T=[];W=[]
    for k in range(m+1):
        pe,ve=(r[0],r[1]) if k==m else (R[k]-.6*U0[k],U0[k]); t,a=guess(pe-pts[k][0],pts[k][1],ve); T.append(t);W.append(a.ravel())
    s=S(x0=np.concatenate([U0.ravel(),T]+W),p=np.concatenate([X.ravel(),l[0],l[1],r[0],r[1],[lam]]),lbx=lbx,ubx=np.inf,lbg=lo,ubg=hi); ok=S.stats()["success"]; z=np.array(s["x"]).ravel(); g=np.array(s["g"]).ravel(); vio=max((lo-g).max(),(g-hi).max())
    return (float(s["f"]) if vio<1e-3 else 1e9),z[:2*m].reshape(m,2),z[2*m:3*m+1],ok,z[3*m+1:].reshape(m+1,N,2)

def full(X,U,T,Ac,ft,lam):
    """whole flight (base to base), warm-started from the stored plan, solved tightly"""
    m=len(X); S,lo,hi,lbx=build(m,ft,dict(max_iter=300,tol=1e-6,acceptable_iter=0,constr_viol_tol=1e-7,mu_init=1e-3,mu_strategy="monotone",warm_start_init_point="yes")); z=np.zeros(4)
    s=S(x0=np.concatenate([U.ravel(),T,np.array(Ac).ravel()]),p=np.concatenate([X.ravel(),z,z,[lam]]),lbx=lbx,ubx=np.inf,lbg=lo,ubg=hi); z=np.array(s["x"]).ravel(); return z[:2*m].reshape(m,2),z[2*m:3*m+1],z[3*m+1:].reshape(m+1,N,2)
