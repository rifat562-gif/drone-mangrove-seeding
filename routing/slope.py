"""Review 2, point 3: how linear is the landing offset? One slope for all directions against separate slopes along and across the wind. Disc of all velocities up to 5 m/s."""
import numpy as np, experiments as E, seeding_sim as S, polish as P
def rep(nm,u,o):
    x,y=u.T; n=len(u)
    def one(ls_or_minimax):
        # unknown c (2), k (1)
        A=np.zeros((2*n,3)); A[:n,0]=1; A[n:,1]=1; A[:n,2]=x; A[n:,2]=y; b=np.r_[o[:,0],o[:,1]]; s=np.linalg.lstsq(A,b,rcond=None)[0]
        e=np.hypot(*(b-A@s).reshape(2,n)); 
        if ls_or_minimax:
            from scipy.optimize import minimize
            f=lambda z: np.hypot(*(b-A@z).reshape(2,n)).max(); r=minimize(f,s,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-7,maxiter=5000)); s=r.x; e=np.hypot(*(b-A@s).reshape(2,n))
        r2=1-((b-A@s)**2).sum()/((o-o.mean(0))**2).sum(); return s,e.max(),r2
    B=np.c_[np.ones(n),u]; k=np.linalg.lstsq(B,o,rcond=None)[0]; e=np.hypot(*(o-B@k).T)
    print(nm,'| one slope LSQ k=%.3f max %.3f R2 %.5f'%(one(0)[0][2],one(0)[1],one(0)[2]),'| one slope minimax k=%.3f max %.3f'%(one(1)[0][2],one(1)[1]),'| matrix slopes',k[1:].round(3).tolist(),'max %.3f R2 %.5f'%(e.max(),1-((o-B@k)**2).sum()/((o-o.mean(0))**2).sum()))
def disc(V,m=25): r=np.linspace(0,V,m); a=np.linspace(0,2*np.pi,48,endpoint=False); return np.array([(q*np.cos(t),q*np.sin(t)) for q in r for t in a])
for s,u10 in E.SITES.items():
    ft=P.fit(u10); U=disc(5.); off=np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); rep(s+' seed',U,off); q=np.hypot(*off[np.hypot(*U.T)>4.99].T); print('  offset at 5 m/s',q.min().round(2),q.max().round(2))
pay=dict(mass=.15,density=1200.)
U=disc(10.,13); c=dict(E.base_cfg(),ball_density=1200.); o=np.array([S.fall_offsets(30.,np.hypot(*v),np.array([np.arctan2(v[1],v[0])]),np.zeros(1),5.2,np.zeros((1,2)),mass=.15,cfg=c)[0] for v in U]); rep('sensor 30 m',U,o)
