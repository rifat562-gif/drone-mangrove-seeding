"""Table of leg costs with corners (from cornerdata.py) and the search that uses it (corner.c)."""
import ctypes as ct,os,pickle,sys,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as sl
HERE=os.path.dirname(os.path.abspath(__file__)); ND,NA,NB,DMAX=18,13,25,80.; SC=(ND-1)/np.log(1+DMAX/2)
def ud(d): return np.minimum(SC*np.log1p(np.asarray(d)/2),ND-1)
def _classes():
    """corner pairs that mean the same: mirrored path, path flown backwards, +180 = -180"""
    p={}
    def rep(a,b):
        S=set(); st=[(a,b)]
        while st:
            x=st.pop()
            if x in S: continue
            S.add(x); a_,b_=x; st+=[(-a_,-b_),(b_,a_)]
            if abs(a_)==12: st.append((-a_,b_))
            if abs(b_)==12: st.append((a_,-b_))
        return max(S)
    c={}; idx=np.zeros((NA,NB),int)
    for a in range(NA):
        for b in range(NB): idx[a,b]=c.setdefault(rep(a,b-12),len(c))
    return idx,len(c)
IDX,NC=_classes()
def _w3(d,a,b):
    a=a/15.; b=b/15.; f=np.where(a<0,-1.,1.); a=a*f; b=b*f+12; u=ud(d); x=np.minimum(u.astype(int),ND-2); y=np.minimum(a.astype(int),NA-2); z=np.clip(b.astype(int),0,NB-2); fx,fy,fz=u-x,a-y,b-z; J=[];W=[]
    for i in (0,1):
        for j in (0,1):
            for k in (0,1): J.append((x+i)*NC+IDX[y+j,z+k]); W.append((fx if i else 1-fx)*(fy if j else 1-fy)*(fz if k else 1-fz))
    return np.array(J).T,np.array(W).T
def _w2(d,a):
    a=np.abs(a)/15.; u=ud(d); x=np.minimum(u.astype(int),ND-2); y=np.minimum(a.astype(int),NA-2); fx,fy=u-x,a-y; J=[];W=[]
    for i in (0,1):
        for j in (0,1): J.append((x+i)*NA+y+j); W.append((fx if i else 1-fx)*(fy if j else 1-fy))
    return np.array(J).T,np.array(W).T
def _solve(J,W,y,P,m,w0=None):
    r=np.repeat(np.arange(len(y)),J.shape[1]); A=sp.csr_matrix((W.ravel(),(r,J.ravel())),shape=(len(y),m)); w0=np.ones(len(y)) if w0 is None else w0; w=w0.copy()
    for _ in range(4): G=A.T@sp.diags(w)@A+P; x=sl.spsolve(G.tocsc(),A.T@(w*y)); e=np.abs(y-A@x); s=1.5*np.median(e)+1e-3; w=w0*np.minimum(1.,2*s/np.maximum(e,1e-9))          # Huber weights
    return x,A@x
def fit(R,V,smooth=.3,wt=None,prior=None,ridge=1e-6):
    """R: list of (d, corners, y) of flights.  Returns H[ND,NA,NB], B[ND,NA] (extra time on top of d/V)"""
    D=[];A=[];C=[];Y=[];D2=[];A2=[];Y2=[];G1=[];G2=[]
    for f_,(d,c,y) in enumerate(R):
        w_=1. if wt is None else float(wt[f_]); G1+=[w_]*(len(d)-2); G2+=[w_,w_]; k=np.arange(1,len(d)-1); D.append(d[k]);A.append(c[k-1]);C.append(c[k]);Y.append(y[k]-d[k]/V); D2+=[d[0],d[-1]];A2+=[c[0],c[-1]];Y2+=[y[0]-d[0]/V,y[-1]-d[-1]/V]
    D,A,C,Y=map(np.concatenate,(D,A,C,Y)); J,W=_w3(D,A,C); rows=[]
    def pen(L): q=sp.csr_matrix((np.array([v for l in L for v in l[1]],float),([i for i,l in enumerate(L) for _ in l[0]],[j for l in L for j in l[0]])),shape=(len(L),M)); return smooth*(q.T@q)
    M=ND*NC; h0=np.zeros((ND,NC)); b0=np.zeros((ND,NA))
    if prior is not None: h0[:,IDX]=prior[0]; b0=np.array(prior[1],float)
    Y=Y-(h0.ravel()[J]*W).sum(1); g=lambda x,a,b: x*NC+IDX[a,b]; L=[((g(x-1,a,b),g(x,a,b),g(x+1,a,b)),(1,-2,1)) for x in range(1,ND-1) for a in range(NA) for b in range(NB)]+[((g(x,a-1,b),g(x,a,b),g(x,a+1,b)),(1,-2,1)) for x in range(ND) for a in range(1,NA-1) for b in range(NB)]+[((g(x,a,b-1),g(x,a,b),g(x,a,b+1)),(1,-2,1)) for x in range(ND) for a in range(NA) for b in range(1,NB-1)]
    x,p=_solve(J,W,Y,pen(L)+ridge*sp.eye(M),M,np.array(G1)); H=(x.reshape(ND,NC)+h0)[:,IDX]; st=dict(legs=len(Y),rmse=float(np.sqrt(np.mean((p-Y)**2))),mae=float(np.abs(p-Y).mean()),mean=float((Y+D/V).mean()))
    M=ND*NA; g=lambda x,a: x*NA+a; L=[((g(x-1,a),g(x,a),g(x+1,a)),(1,-2,1)) for x in range(1,ND-1) for a in range(NA)]+[((g(x,a-1),g(x,a),g(x,a+1)),(1,-2,1)) for x in range(ND) for a in range(1,NA-1)]
    J,W=_w2(np.array(D2),np.array(A2)); x,p=_solve(J,W,np.array(Y2)-(b0.ravel()[J]*W).sum(1),pen(L)+ridge*sp.eye(M),M,np.array(G2)); return H.astype(np.float32),(x.reshape(ND,NA)+b0).astype(np.float32),st
def table(nm):
    """table of an application: fitted once from corner_<nm>.pkl (cornerdata.py), then kept in tab_<nm>.pkl"""
    f=os.path.join(HERE,"tab_%s.pkl"%nm)
    if not os.path.exists(f): t=fit(pickle.load(open(os.path.join(HERE,"corner_%s.pkl"%nm),"rb")),5.); print("table",nm,t[2],flush=True); pickle.dump(t[:2],open(f,"wb"))
    return pickle.load(open(f,"rb"))
def predict(tab,d,c,V):
    """leg costs of one flight from the table"""
    H,B=tab; h=np.zeros((ND,NC)); h[:,IDX]=H; k=np.arange(1,len(d)-1); J,W=_w3(d[k],c[k-1],c[k]); q=(h.ravel()[J]*W).sum(1); J,W=_w2(d[[0,-1]],c[[0,-1]]); e=(B.ravel()[J]*W).sum(1); return np.r_[e[0],q,e[1]]+d/V
lib=ct.CDLL(HERE+"/libcorner.so"); _f=np.ctypeslib.ndpointer(np.float32,flags="C"); _i=np.ctypeslib.ndpointer(np.int32,flags="C")
lib.corner_ils.restype=ct.c_long; lib.corner_ils.argtypes=[ct.c_int,_f,_f,_f,_f,_f,ct.c_float,ct.c_int,ct.c_int,_i,_i,_i,ct.c_int,ct.c_double,ct.c_uint64,ct.c_double,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.POINTER(ct.c_double)]
lib.route_cost.restype=ct.c_double; lib.route_cost.argtypes=[ct.c_int,_f,_f,_f,_f,_f,ct.c_float,_i,ct.c_int]
class Inst:
    def __init__(q,X,tab,V,KN=30):
        P=np.vstack([X,[[0.,0.]]]); d=P[None]-P[:,None]; D=np.hypot(d[...,0],d[...,1]); q.n=len(X); q.D=np.ascontiguousarray(D,np.float32); q.U=np.ascontiguousarray(ud(D),np.float32); q.T=np.ascontiguousarray(np.degrees(np.arctan2(d[...,1],d[...,0]))/15.,np.float32); q.H,q.B=(np.ascontiguousarray(z,np.float32) for z in tab); q.V=V
        E=D[:-1,:-1]+np.diag(np.full(q.n,1e9)); q.KN=min(KN,q.n-1); q.nb=np.ascontiguousarray(np.argsort(E,1,kind="stable")[:,:q.KN],np.int32)
    def cost(q,b): return sum(lib.route_cost(q.n,q.U,q.D,q.T,q.H,q.B,q.V,np.array([q.n]+list(z)+[q.n],np.int32),len(z)) for z in b)
    def ils(q,b,Q,tl,seed=1,T0=1.,T1=.05,cbar=10.,L=10,N2=10):
        K=len(b); R=np.full((K,Q+2),q.n,np.int32); ln=np.array([len(z) for z in b],np.int32)
        for k,z in enumerate(b): R[k,1:len(z)+1]=z
        c=ct.c_double(); it=lib.corner_ils(q.n,q.U,q.D,q.T,q.H,q.B,q.V,K,Q,R,ln,q.nb,q.KN,tl,seed,T0,T1,cbar,L,N2,ct.byref(c)); return c.value,[[int(x) for x in R[k,1:ln[k]+1]] for k in range(K) if ln[k]],it
