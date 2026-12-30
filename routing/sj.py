"""parts of the method: listed velocities for a given route, then free velocities"""
import sys,json,time,numpy as np,experiments as E,full as Fu,pg3 as pg,fine as Fn,joint as J,pickle
from safepool import SafePool
class Light:
    """what the method needs besides the routes: weights and tables for the 36 listed velocities, but no matrix over all pairs of targets"""
    def __init__(q,site,cap,X): q.site,q.cap,q.X=site,cap,X; q.lam=J.LAM[0] if cap<=30 else J.LAM[1]; q.off,q.add,_=Fn.seed_tables(E.SITES[site],q.lam,J._ft(site)); q.I=None
def route_dp(X,z,off,add,V=5.,A=3.,run=.6):
    """best listed velocities for one route in both directions: (cost, order, option per target)"""
    from adaptive import COARSE
    m=len(z); fw=[];bw=[]; st=en=None; S0=np.empty((m,36)); E0=S0.copy()
    for s in range(0,max(m-1,1),5):                      # only the legs between neighbours on the route, six targets at a time
        w=z[s:s+6]; C,s_,e_=Fn.build(X[w],np.tile(COARSE,(len(w),1)),off,add,V,A,run); S0[s:s+6]=s_; E0[s:s+6]=e_
        for i in range(len(w)-1): fw.append(C[i,i+1].astype(np.float64)); bw.append(C[i+1,i].astype(np.float64))
    st,en=S0,E0; best=None
    for o in (list(range(m)),list(range(m))[::-1]):
        f=st[o[0]].astype(np.float64); B=[]
        for i,j in zip(o[:-1],o[1:]): g=f[:,None]+(fw[i] if j>i else bw[j]); k=g.argmin(0); B.append(k); f=g[k,np.arange(g.shape[1])]
        e=f+en[o[-1]]; h=int(e.argmin()); c=float(e[h]); H=[h]
        for k in B[::-1]: H.append(int(k[H[-1]]))
        if best is None or c<best[0]-1e-9: best=(c,[int(z[i]) for i in o],COARSE[H[::-1]])
    return best
def tuned(S,b,pool):
    X=S.X
    if S.I is not None: 
        S.I.bind(); b=[min((list(z),list(z)[::-1]),key=S.I.route_cost) for z in b]; Q=[]
        for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); Q.append((X[z],5*Fn.ALLV[S.pose[z,h]],S.site,S.lam))
    else:
        W_=[route_dp(X,list(z),S.off,S.add) for z in b]; b=[w[1] for w in W_]; Q=[(X[w[1]],5*Fn.ALLV[w[2]],S.site,S.lam) for w in W_]
    R=pool.map(Fu.tr,Q,chunksize=1)
    if not all(x[0] for x in R): return None
    U=np.zeros((len(X),2))
    for z,x in zip(b,R): U[z]=x[1]
    return J.State(X,b,U,S.site,S.cap,[x[2] for x in R],[x[5] for x in R])
