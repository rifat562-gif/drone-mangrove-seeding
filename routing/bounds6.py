"""Lower bounds for ANY speed, direction and steering on the 20 main fields and on satellite layouts, for several weights of a hit at once.
Needs the leg table of free3.py (python free3.py table).   python bounds6.py main Chakaria 0,1,..      python bounds6.py real nijhum_dwip_2_precision
Every instance: objective (weight 12.5 s for a tank of 30, 6.4 s for 100) and job time alone (weight 0).  Multipliers start on a coarse set of cells."""
import sys,os,json,time,math,ctypes as ct,numpy as np,scipy.sparse as sp,free3 as F,experiments as E
from scipy.optimize import linprog
f,d,I,h2,u8,i_,D_=F.f,F.d,F.I,F.h2,F.u8,ct.c_int,ct.c_double
G=ct.CDLL("./libfree4.so"); G.set_cells.argtypes=[h2,i_,i_,D_]+[d]*5
G.build_min.argtypes=[i_,i_,i_,d,d,I,I,d,D_,d,u8,f,f]; G.build_near.argtypes=[i_,i_,i_,I,d,d,I,I,D_,h2,h2]; G.route.argtypes=[i_,i_,i_,i_,I,h2,h2,d,f,f,f,u8,i_,i_,f,f,d,i_,I,i_,I,d,d]; G.route.restype=D_
D,L,Tu=F.D,F.L,F.Tu
SUB=np.array([q for q in range(D) if (F.PS[q],) and ((F.PS[q]==1 and F.PH[q]%8==0) or (F.PS[q]==3 and F.PH[q]%4==0) or (F.PS[q] in (5,7,9) and F.PH[q]%3==0))])          # 66 cells for the first multipliers
_ok=False
def load():
    global _ok
    if not _ok: F.load(); G.set_cells(F._T,F.NB,F.NG,F.WG,F.LO,F.HI,F.NM,F.WD,F.EPS); _ok=True
def env(r,m):
    """lower convex envelope of the route values r[1..Q] at the average length m, as (value, lengths, weights)"""
    Q=len(r)-1
    if m==Q: return r[Q],[Q],[1.]
    b=(1e30,)
    for a in range(1,int(math.floor(m))+1):
        for c in range(int(math.ceil(m)),Q+1):
            w=1. if a==c else (c-m)/(c-a); v=w*r[a]+(1-w)*r[c]
            if v<b[0]: b=(v,a,c,w)
    v,a,c,w=b; return (v,[a],[1.]) if a==c or w>1-1e-12 else (v,[a,c],[w,1-w])
class Bound:
    def __init__(q,site,X,lams,nb=22):
        load(); ft=F.FT[site]; q.n=n=len(X); q.lams=lams; q.add=np.ascontiguousarray([F.adds(ft,l) for l in lams]); q.R=R=np.ascontiguousarray(X[:,None]/L-F.offn(ft,F.UV)); A=np.ascontiguousarray(R-.6*5/L*F.UV); nl=len(lams)
        q.cma=np.empty((nl,n,n,D),np.float32); q.cmb=q.cma.copy(); Y=np.ascontiguousarray(X/L); W=np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)); full=np.zeros((n,n),np.uint8); np.put_along_axis(full,np.argsort(W,0)[:min(56,n)],1,0)
        G.build_min(n,D,nl,R,A,F.PS,F.PH,q.add,Tu,Y,full,q.cma,q.cmb); q.cmin=np.ascontiguousarray(q.cmb.min(3)); cm=q.cma[0].min(2); q.nb=nb=min(nb,n-1); q.nbr=np.ascontiguousarray(np.argsort(cm,0)[:nb].T,np.int32); q.near=np.zeros((n,n),np.uint8); q.near[q.nbr,np.arange(n)[:,None]]=1
        q.Cn=np.empty((n,nb,D,D),np.uint16); q.rm=np.empty((n,nb,D),np.uint16); G.build_near(n,D,nb,q.nbr,R,A,F.PS,F.PH,Tu,q.Cn,q.rm); s0,q.en=F.base(R,A,np.zeros(D)); q.st=[np.ascontiguousarray(s0+a[None],np.float32) for a in q.add]
        q.Cs=np.ascontiguousarray(q.Cn[:,:,SUB][:,:,:,SUB]); q.rs=np.ascontiguousarray(q.Cs.min(3)); q.es=np.ascontiguousarray(q.en[:,SUB]); q.z=np.zeros((1,1,1),np.float32); q.last=None
    def ev(q,l,Q,mu,tl,fine=True,M=1):
        c=np.zeros((len(tl),M,q.n),np.int32); v=np.zeros((len(tl),M)); r=np.zeros(Q+1); T=np.array(tl,np.int32)
        if fine: G.route(q.n,D,Q,q.nb,q.nbr,q.Cn,q.rm,q.add[l],q.cma[l],q.cmb[l],q.cmin[l],q.near,q.nb,1,q.st[l],q.en,mu,len(tl),T,M,c,v,r)
        else: G.route(q.n,len(SUB),Q,q.nb,q.nbr,q.Cs,q.rs,np.ascontiguousarray(q.add[l][SUB]),q.z,q.z,q.z,q.near,q.nb,0,np.ascontiguousarray(q.st[l][:,SUB]),q.es,mu,len(tl),T,M,c,v,r)
        return r,c,v
    def final(q,l,Q,mu):
        """valid bound with the turnarounds, for the least number of flights and up to three more"""
        n=q.n; K=-(-n//Q); r=q.ev(l,Q,mu,[Q])[0]; s=mu.sum(); le=np.arange(1,Q+1); o={}
        for k in range(K,K+4):
            if k*Q==n: o[k]=s+k*r[Q]+180*k
            else: C=(r[2:]-r[1:-1]) if Q>1 else np.zeros(1); C=np.r_[C,np.linspace(-6,6,481)]; o[k]=max(s+n*c+k*(r[1:]-c*le).min()+180*k for c in C)
        return min(o.values()),o
class Box:
    """Multipliers by cutting planes in a box: every route that was found gives one row  eta + (visits).mu <= cost;  the linear programme maximises the bound of all rows within +-D around the best multipliers."""
    def __init__(s,b,l,Q,mu,fine=True,M=300):
        s.b,s.l,s.Q,s.n,s.fine=b,l,Q,b.n,fine; s.K=-(-b.n//Q); m=b.n/s.K; s.full=m==Q; s.le=[Q] if s.full else sorted({int(m),int(np.ceil(m)),(int(m)+Q)//2,Q}); s.M=min(M//len(s.le),b.n); s.A=[];s.c=[]; s.best=-1e9; s.mu=mu.copy(); s.h=[]; s.add(mu)
    def add(s,mu):
        r,c,v=s.b.ev(s.l,s.Q,mu,s.le,s.fine,s.M); L=mu.sum()+s.K*(r[s.Q] if s.full else r[1:].min())
        for x,y in zip(c,v): ok=y<1e20; x=x[ok].astype(np.float32); s.A.append(sp.csr_matrix(x)); s.c.append(y[ok]+x@mu)
        s.h.append(L)
        if L>s.best: s.best,s.mu=L,mu.copy(); return True
        return False
    def step(s,D,keep=2500):
        A=sp.vstack(s.A).tocsr(); c=np.concatenate(s.c)
        if len(c)>keep: o=np.argsort(c-A@s.mu)[:keep]; A=A[o]; c=c[o]; s.A=[A]; s.c=[c]
        q=linprog(-np.r_[np.ones(s.n),s.K],A_ub=sp.hstack([A,sp.csr_matrix(np.ones((A.shape[0],1)))]).tocsr(),b_ub=c,bounds=[(m-D,m+D) for m in s.mu]+[(None,None)],method="highs"); return (q.x[:s.n],-q.fun) if q.x is not None else (s.mu.copy(),s.best)
    def run(s,its,D,log=False):
        for it in range(its):
            mu,P=s.step(D); b0=s.best; ok=s.add(mu); g=(s.h[-1]-b0)/max(P-b0,1e-9)
            if log: print("   %2d D %.4f predicted %.1f got %.1f best %.1f"%(it+1,D,P,s.h[-1],s.best),flush=True)
            D=max(D*(1.5 if ok and g>.5 else 1. if ok and g>=.1 else .6),2e-3)
            if P-s.best<.1: break
        return s.mu,s.best
def guess(X,ub,Q):
    """first multipliers: the cost of the nearest neighbours, scaled to the value of the plan"""
    W=np.hypot(*(X[:,None]-X[None]).transpose(2,0,1)); s=np.sort(W,1)[:,1:4]; w=1.+.25*s[:,0]+.12*s[:,1]+.08*s[:,2]+.004*np.hypot(*X.T); return w*ub/w.sum()
def run(site,X,name,ubs,out,log=False,its={30:(26,16),100:(16,10)}):
    """ubs: {tank: (objective without turnarounds, flight time)} of a plan, only for the first guess"""
    t0=time.time(); b=Bound(site,X,[12.5,6.4,0.]); ts=time.time()-t0; R=[]
    for Q in (30,100):
        l=0 if Q==30 else 1; ub,ft=ubs[Q]; t=time.time(); s=Box(b,l,Q,guess(X,ub,Q),False); m,c0=s.run(60,.3); tc=time.time()-t
        for lam,tag,D in ((l,"obj",.1 if Q==30 else .05),(2,"time",.05 if Q==30 else .03)):
            t=time.time(); s=Box(b,lam,Q,m); m,v=s.run(its[Q][tag=="time"],D,log); B,o=b.final(lam,Q,m); r=dict(name=name,site=site,n=len(X),cap=Q,lam=b.lams[lam],what=tag,bound=float(B),flights={k:float(x) for k,x in o.items()},coarse=round(c0,1),start=round(s.h[0],1),its=len(s.h),sec=[round(ts),round(tc),round(time.time()-t)]); R.append(r); print(r,flush=True)
            if out: open(out,"a").write(json.dumps(r)+"\n"); np.save("ctab/mu6_%s_%d_%s.npy"%(name,Q,tag),m)
            m=m*ft/ub if tag=="obj" else m
    return b,R
if __name__=="__main__":
    M={}
    for r in map(json.loads,open("main2.jsonl")): M[r["site"],r["cap"],r["seed"]]=(r["final"]-180*r["k"],r["flight"])
    done={(r["name"],r["cap"],r["what"]) for r in map(json.loads,open("bounds6.jsonl"))} if os.path.exists("bounds6.jsonl") else set()
    if sys.argv[1]=="main":
        site=sys.argv[2]
        for sd in [int(x) for x in sys.argv[3].split(",")]:
            nm="%s_%d"%(site[0],sd)
            if (nm,100,"time") in done: continue
            run(site,E.field(sd),nm,{c:M[site,c,sd] for c in (30,100)},"bounds6.jsonl")
    else:
        from real3 import load as rl
        for nm in sys.argv[2:]:
            if (nm,100,"time") in done: continue
            Z,X,site=rl(nm); U={r["cap"]:(r["final"]-180*r["k"],r["flight"]) for r in map(json.loads,open("turn_realF.jsonl")) if r["name"]==nm}; run(site,X,nm,U,"bounds6.jsonl",True)
