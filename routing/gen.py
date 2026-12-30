"""General tools for the tests with continuous velocities: any object, height, speed limit (VV, AA in the environment), run-in, and wrong models of the release point."""
import os,json,numpy as np,wnlp as W,wfat2 as F2,fine as Fn,pg3 as pg,seeding_sim as S,experiments as E,polish as P
from adaptive import COARSE
V,A=W.V,W.A; LL,Tu=W.LL,W.Tu; EX=[(i,j) for i in range(6) for j in range(6-i)]; _FT={}
def fall(h,u10,pay,U): c=dict(E.base_cfg(),ball_density=pay["density"]); return np.array([S.fall_offsets(h,np.hypot(*v),np.array([np.arctan2(v[1],v[0])]),np.zeros(1),u10,np.zeros((1,2)),mass=pay["mass"],cfg=c)[0] for v in U])
def ftof(h,u10,pay,pc=(1.,0.,0.)):
    g=np.linspace(-V,V,21); x,y=(z.ravel() for z in np.meshgrid(g,g)); m=np.hypot(x,y)<=V*1.002; U=np.c_[x[m],y[m]]; o=fall(h,u10,pay,U); B=np.stack([(U[:,0]/V)**i*(U[:,1]/V)**j for i,j in EX],1); co=np.linalg.lstsq(B,o,rcond=None)[0]; err=np.abs(B@co-o).max(); sc=np.array([V**(i+j) for i,j in EX])[:,None]; return EX,co/sc,np.array(pc,float),float(err)
def const(ft,c): co=np.zeros_like(ft[1]); co[ft[0].index((0,0))]=c; return ft[0],co,ft[2]
def offv(ft,U): return np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1)
def pen(ft,lam,U): s=(np.asarray(U)**2).sum(-1); return lam*(-ft[2][1]*s-ft[2][2]*s*s)
def tr(a):
    X,U0,key,ft,lam,run=a; ft=_FT.setdefault(key,ft); F2.RUN=run; z=(np.zeros(2),np.zeros(2))
    for f in (.8,1.02,.2):
        W.FAC[1]=f; v,u,T,vio,ac=F2.solve(X,z,z,U0*.9999,ft,lam,lambda U:offv(ft,U),{"max_iter":400})
        if v<1e8: return True,u,T,0,0,ac
    return False,None,None,0,0,None
def inst(X,ft,lam,cap,run=.6,big=1e5): U=V*Fn.ALLV; return pg.Inst(X,*Fn.build(X,np.tile(COARSE,(len(X),1)),offv(ft,U),run+pen(ft,lam,U),V,A,run),cap,big,180.)
def start(I,b):
    I.bind(); H=[]; b=[min((list(z),list(z)[::-1]),key=I.route_cost) for z in b]
    for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); H.append(V*Fn.ALLV[COARSE[h]])
    return b,H
def tune(X,b,H,key,ft,lam,pool,run=.6):
    """objective, flight time, velocities"""
    R=pool.map(tr,[(X[z],h,key+str(run),ft,lam,run) for z,h in zip(b,H)],chunksize=1)
    if not all(r[0] for r in R): return None
    U=np.zeros((len(X),2)); t=0.
    for z,r in zip(b,R): U[z]=r[1]; t+=r[2].sum()
    t+=run*len(X); return t+pen(ft,lam,U).sum(),t,U,[r[2] for r in R],[r[5] for r in R]
def fly(X,b,U,ft):
    """flight time of an order with given release velocities and the TRUE release points"""
    t=0.; z=np.zeros((1,2))
    for r in b: u=U[r]; R=X[r]-offv(ft,u); A_=R-.6*u; t+=float((W.LT.legs((np.vstack([A_,z])-np.vstack([z,R]))/LL,np.vstack([z,u])/V*.9999,np.vstack([u,z])/V*.9999,2e-4)*Tu).sum())+.6*len(r)
    return t
def start_light(X,b,ft,lam,run=.6):
    """as start(), but only with the legs along the routes (no matrix over all pairs)"""
    from sj import route_dp
    U=V*Fn.ALLV; W_=[route_dp(X,list(z),offv(ft,U),run+pen(ft,lam,U),V,A,run) for z in b]; return [w[1] for w in W_],[V*Fn.ALLV[w[2]] for w in W_]
