"""Joint stage: after fine-tuning, keep changing order AND velocities together. Every accepted change is measured with fine-tuned flight times of the changed part."""
import sys,time,json,wfat as WF,ctypes as ct,numpy as np,multiprocessing as mp,wnlp as W,polish as P,fine as Fn,experiments as E
G=ct.CDLL("./libdp.so"); d=Fn.d; f=Fn.f; I=Fn.I; i_,D_=ct.c_int,ct.c_double; G.tabs.argtypes=[i_,i_,d,d,f,f]; G.tabs(len(Fn._k[0]),len(Fn._k[1]),*Fn._k); G.windows.argtypes=[i_,I,d,I,d,I,I,d,I,i_,I,d,d,d,D_,d,I]; ML=24; LL,Tu=25/3,5/3
import os
LAM=[float(z) for z in os.environ.get("LAMS","12.5,6.4").split(",")]; GM=float(os.environ.get("GM","6")); TOP=int(os.environ.get("TOP","2"))
H60=np.array([s*24+2*h for s in range(5) for h in range(12)],np.int32); H120=np.arange(120,dtype=np.int32)
class State:
    def __init__(q,X,routes,U,site,cap,T,Ac):
        q.X=X; q.r=[list(map(int,z)) for z in routes]; q.U=U.copy(); q.site=site; q.cap=cap; q.lam=LAM[0] if cap<=30 else LAM[1]; q.ft=_ft(site); q.off=np.array([[float(z) for z in P.off_of(q.ft,5*v)] for v in Fn.ALLV]); p0=float(P.p_of(q.ft,(0.,0.))); q.p0=p0; q.add=np.array([.6+q.lam*(p0-float(P.p_of(q.ft,5*v))) for v in Fn.ALLV]); q.bias=.03
        q.nbr=np.argsort(np.hypot(*(X[:,None]-X[None]).transpose(2,0,1))+np.eye(len(X))*1e9,1)[:,:12]; q.T=[None]*len(q.r); q.R=q.X-q.offv(q.U); q.pos()
        q.T=[np.array(t,float) for t in T]
        q.Ac=[list(a) for a in Ac]
        assert all(len(t)==len(r)+1 for t,r in zip(q.T,q.r))
    def offv(q,U): return np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(q.ft,(U[:,0],U[:,1]))],1)
    def pen(q,U): s=(U**2).sum(-1); return q.lam*(-q.ft[2][1]*s-q.ft[2][2]*s*s)
    def pos(q):
        q.at={}
        for k,r in enumerate(q.r):
            for p,v in enumerate(r): q.at[v]=(k,p)
    def legs(q,k):
        r=q.r[k]; U=q.U[r]; R=q.R[r]; A=R-.6*U; z=np.zeros((1,2)); q.T[k]=W.LT.legs((np.vstack([A,z])-np.vstack([z,R]))/LL,np.vstack([z,U])/5*.9999,np.vstack([U,z])/5*.9999,2e-4)*Tu
    def total(q): return sum(t.sum() for t in q.T)+.6*len(q.X)+q.pen(q.U).sum()+180*len(q.r)
    def ctx(q,k,a,b,c=2):
        """window of route k around positions a..b-1: (first free position, end), left state, right state"""
        r=q.r[k]; lo=max(0,a-c); hi=min(len(r),b+c); L=None if lo==0 else r[lo-1]; Rr=None if hi==len(r) else r[hi]; return lo,hi,L,Rr
    def old(q,k,lo,hi): return q.T[k][lo:hi+1].sum()+.6*(hi-lo)+q.pen(q.U[q.r[k][lo:hi]]).sum()
    def dp(q,ws,D,jit=0.):
        """ws: list of (seeds, L, R)"""
        n=len(ws); m=np.array([len(w[0]) for w in ws],np.int32); x=np.zeros((n,ML,2)); lk=np.zeros(n,np.int32); rk=lk.copy(); lr=np.zeros((n,2)); ra=lr.copy(); lp=lk.copy(); rp=lk.copy(); sn=q.snap
        for j,(s,L,Rr) in enumerate(ws):
            x[j,:len(s)]=q.X[s]/LL
            if L is not None: lk[j]=1; lr[j]=q.R[L]/LL; lp[j]=sn[L]
            if Rr is not None: rk[j]=1; ra[j]=(q.R[Rr]-.6*q.U[Rr])/LL; rp[j]=sn[Rr]
        o=np.zeros(n); a=np.zeros((n,ML),np.int32); G.windows(n,m,x,lk,lr,lp,rk,ra,rp,len(D),D,np.ascontiguousarray(q.off/LL),np.ascontiguousarray(.36*Fn.ALLV),q.add+jit,Tu,o,a); return o,a
    @property
    def snap(q): return np.argmin(((q.U[:,None]/5-Fn.ALLV[None])**2).sum(2),1).astype(np.int32)
def moves(q,u):
    """each move: list of (route, a, b, new seeds for positions a..b-1)"""
    out=[]; k,p=q.at[u]; r=q.r[k]; out.append([(k,max(0,p-1),min(len(r),p+2),r[max(0,p-1):p+2])])       # same order, other speeds and directions
    for v in q.nbr[u]:
        v=int(v); kv,pv=q.at[v]; rv=q.r[kv]
        # swap: u (and followers) takes a place next to v
        for side in (-1,1):
            for l in (1,2,3):
                a=pv+1 if side==1 else pv-l; b=a+l
                for s in ((0,) if l==1 else (0,-(l-1))):
                    c=p+s; e=c+l
                    if a<0 or b>len(rv) or c<0 or e>len(r): continue
                    if k==kv and not (b<=c or e<=a): continue
                    A=rv[a:b]; B=r[c:e]
                    for x in ((0,) if l==1 else (0,1)):
                        for y in ((0,) if l==1 else (0,1)):
                            na=B[::-1] if x else B; nb=A[::-1] if y else A
                            if k==kv:
                                lo,hi=min(a,c),max(b,e); z=list(r[lo:hi]); z[a-lo:b-lo]=na; z[c-lo:e-lo]=nb
                                if hi-lo<=12: out.append([(k,lo,hi,z)])
                                elif abs(a-c)>=l+6: out.append([(kv,a,b,na),(k,c,e,nb)])
                            else: out.append([(kv,a,b,na),(k,c,e,nb)])
        if k==kv:
            if abs(p-pv)<=12:                       # or-opt and reversal
                lo,hi=min(p,pv),max(p,pv)+1; out.append([(k,lo,hi,r[lo:hi][::-1])])
                if hi-lo>2: out.append([(k,lo+1,hi,r[lo+1:hi][::-1])]); out.append([(k,lo,hi-1,r[lo:hi-1][::-1])])
                for l in (1,2,3):
                    s=r[p:p+l]
                    if len(s)<l or v in s: continue
                    rest=[z for z in r if z not in s]; j=rest.index(v)
                    for t in (j,j+1):
                        for w in ((s,) if l==1 else (s,s[::-1])):
                            n=rest[:t]+w+rest[t:]; df=[i for i in range(len(r)) if n[i]!=r[i]]
                            if df and df[-1]-df[0]<14: out.append([(k,df[0],df[-1]+1,n[df[0]:df[-1]+1])])
        else:                                      # exchange tails / heads
            for c,e in ((p+1,pv),(p,pv+1)):
                la=c+len(rv)-e; lb=e+len(r)-c
                if la<=q.cap and lb<=q.cap and la>4 and lb>4: out.append([("x",k,c,kv,e)])
            for c,e in ((p+1,pv+1),(p,pv)):        # head of one with reversed head of the other
                la=c+e; lb=len(r)-c+len(rv)-e
                if la<=q.cap and lb<=q.cap and la>4 and lb>4: out.append([("h",k,c,kv,e)])
    return out
def wins(q,mv):
    """windows of a move: (seeds, L, R, ids of the free seeds) and the current cost of what is replaced; None if it does not fit"""
    z=[];old=0
    if mv[0][0] in ("x","h"):
        t,k,c,kv,e=mv[0]; r,rv=q.r[k],q.r[kv]
        def seq(A,a,B,b): lo=max(0,a-2); hi=min(len(B),b+2); return (A[lo:a]+B[b:hi],A[lo-1] if lo else None,B[hi] if hi<len(B) else None)
        if t=="x": z=[seq(r,c,rv,e),seq(rv,e,r,c)]; l1=max(0,c-2);h1=min(len(r),c+2);l2=max(0,e-2);h2=min(len(rv),e+2); old=q.old(k,l1,h1)+q.old(kv,l2,h2); return z,old
        return None                               # reversed parts change every flight leg: left to the exact check below
    for k,a,b,s in mv:
        lo,hi,L,Rr=q.ctx(k,a,b); r=q.r[k]; w=r[lo:a]+list(s)+r[b:hi]
        if len(w)>ML-2: return None
        z.append((w,L,Rr)); old+=q.old(k,lo,hi)
    return z,old
def ctxkey(q,ws): return tuple((tuple(w),L,Rr,None if L is None else tuple(np.round(q.U[L],2)),None if Rr is None else tuple(np.round(q.U[Rr],2))) for w,L,Rr in ws)
def plen(q,sq): p=q.X[sq]; return np.hypot(*(p[1:]-p[:-1]).T).sum() if len(sq)>1 else 0.
def geo(q,mv,ws):
    """change of straight-line length, metres"""
    X=q.X; Z=lambda v: np.zeros(2) if v is None else X[v]; ln=0
    for w,L,Rr in ws: p=np.vstack([Z(L),X[w],Z(Rr)]); ln+=np.sqrt(((p[1:]-p[:-1])**2).sum(1)).sum()
    if mv[0][0]=="x": t,k,c,kv,e=mv[0]; ol=[(q.r[k],max(0,c-2),min(len(q.r[k]),c+2)),(q.r[kv],max(0,e-2),min(len(q.r[kv]),e+2))]
    else: ol=[(q.r[k],max(0,a-2),min(len(q.r[k]),b+2)) for k,a,b,s in mv]
    for r,lo,hi in ol: p=np.vstack([Z(r[lo-1] if lo else None),X[r[lo:hi]],Z(r[hi] if hi<len(r) else None)]); ln-=np.sqrt(((p[1:]-p[:-1])**2).sum(1)).sum()
    return ln
def tune(a):
    seeds,l,r,U0,site,lam,X,starts=a
    ft=_ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); best=(1e9,None,None,None)
    for U in U0:
        try: W.FAC[1]=0.; f_,u,T,ok,ac=WF.solve(X,l,r,U,ft,lam,offv)
        except Exception: continue
        if f_<best[0]: best=(f_,u,T,ac)
    return best
import pickle
_F=pickle.load(open('fits.pkl','rb'))
def _ft(site):
    if site not in _F: _F[site]=P.fit(E.SITES[site])
    return _F[site]
def apply(q,mv,wz,res):
    """put the change in, with the fine-tuned leg times of the changed windows"""
    for (w,L,Rr),(c,u,T,ac) in zip(wz,res): q.U[w]=u
    if mv[0][0]=="x":
        t,k,c,kv,e=mv[0]; r,rv=q.r[k],q.r[kv]; a,b=q.T[k],q.T[kv]; q.r[k],q.r[kv]=r[:c]+rv[e:],rv[:e]+r[c:]
        q.T[k]=np.concatenate([a[:max(0,c-2)],res[0][2],b[min(len(rv),e+2)+1:]]); q.T[kv]=np.concatenate([b[:max(0,e-2)],res[1][2],a[min(len(r),c+2)+1:]]); ks={k,kv}; a,b=q.Ac[k],q.Ac[kv]; q.Ac[k]=a[:max(0,c-2)]+list(res[0][3])+b[min(len(rv),e+2)+1:]; q.Ac[kv]=b[:max(0,e-2)]+list(res[1][3])+a[min(len(r),c+2)+1:]
    else:
        new={}; ks=set()
        for (k,a,b,s),x in sorted(zip(mv,res),key=lambda z:-z[0][1]):      # from the back, so positions stay right
            r=q.r[k]; lo,hi=max(0,a-2),min(len(r),b+2); q.T[k]=np.concatenate([q.T[k][:lo],x[2],q.T[k][hi+1:]]); q.Ac[k]=q.Ac[k][:lo]+list(x[3])+q.Ac[k][hi+1:]; q.r[k]=r[:a]+list(s)+r[b:]; ks.add(k)
    al=[v for w in wz for v in w[0]]; q.R[al]=q.X[al]-q.offv(q.U[al]); q.pos(); return ks
def run(q,tl,rng,pool,top=TOP,batch=4,log=True,same_only=False,gmax=GM,temp=0.,noise=0.8):
    seenm={}; n=len(q.X); best=None; t0=time.time(); base=q.total(); hist=[(0,base)]; tried=acc=0; cal=[]; order=[]; stats=dict(same=0,order=0); kinds=dict(same=0.,order=0.); z0=np.zeros(2)
    while time.time()-t0<tl:
        while len(order)<batch: order+=list(rng.permutation(n))
        us=[int(order.pop()) for _ in range(batch)]; C=[]; same=[]
        for u in us:
            M=moves(q,u); M=M[:1] if same_only else M; Z=[(m,wins(q,m)) for m in M]; Z=[(m,z) for m,z in Z if z is not None]; Z=Z[:1]+[(m,z) for m,z in Z[1:] if geo(q,m,z[0])<gmax]; flat=[w for m,z in Z for w in z[0]]; uq={}; ids=[uq.setdefault((tuple(w[0]),w[1],w[2]),len(uq)) for w in flat]; o=q.dp([(list(w[0]),w[1],w[2]) for w in uq],H60)[0][ids]; i=0; S=[]
            for m,(ws,old) in Z: g=o[i:i+len(ws)].sum(); i+=len(ws); nl=sum(len(w[0])+1 for w in ws); S.append((g-q.bias*nl-old,m,ws,old,nl,g))
            S0=S[0]; S=sorted(S[1:],key=lambda s:s[0]+noise*rng.gumbel()); keep=[]; seen=set()
            for s in S:
                key=ctxkey(q,s[2])
                if key in seen or seenm.get(key,0)>=1: continue
                seenm[key]=1
                seen.add(key); keep.append(s)
                if len(keep)>=top: break
            k0=ctxkey(q,S0[2]); S0=[S0] if seenm.get(k0,0)<3 else []; seenm[k0]=seenm.get(k0,0)+1; C+=S0+keep; same+=[1]*len(S0)+[0]*len(keep)
        J=[];ix=[]
        for c,s in enumerate(C):
            _,a=q.dp(s[2],H60,jit=.15*rng.random(120) if same[c] and seenm[ctxkey(q,s[2])]>1 else 0.)
            for w,(sd,L,Rr) in enumerate(s[2]):
                l=(z0,z0) if L is None else (q.R[L],q.U[L]); r=(z0,z0) if Rr is None else (q.R[Rr]-.6*q.U[Rr],q.U[Rr]); st=[5*Fn.ALLV[a[w,:len(sd)]]]
                J.append((sd,l,r,st,q.site,q.lam,q.X[sd],0)); ix.append(c)
        res=pool.map(tune,J,chunksize=1); by=[[] for _ in C]
        for c,x in zip(ix,res): by[c].append(x)
        used=set(); fin=[]
        for c,s in enumerate(C):
            v=sum(x[0] for x in by[c]); tried+=1; 
            if v<1e8: cal.append((s[5]-v)/s[4]); fin.append((v-s[3],c))
        T_=temp*max(0.,1-(time.time()-t0)/(.85*tl))
        for dl,c in sorted(fin):
            if dl>-2e-3 and (T_<=0 or abs(dl)<1e-2 or dl>-T_*np.log(rng.random())): continue
            m=C[c][1]; ks={m[0][1],m[0][3]} if m[0][0]=="x" else {z[0] for z in m}
            if ks&used: continue
            b=q.total(); sv=(q.U.copy(),q.R.copy(),[list(r) for r in q.r],list(q.T),[list(x) for x in q.Ac]); used|=apply(q,m,C[c][2],by[c]); e=q.total()
            if abs(e-b-dl)>2e-2 or any(len(t)!=len(r)+1 for t,r in zip(q.T,q.r)): q.U,q.R,q.r,q.T,q.Ac=sv; q.pos(); stats['undo']=stats.get('undo',0)+1
            else: acc+=1; kd="same" if same[c] else "order"; stats[kd]+=1; kinds[kd]+=b-e
        v=q.total()
        if best is None or v<best[0]-1e-3: best=(v,q.U.copy(),[list(r) for r in q.r],[t.copy() for t in q.T],[list(x) for x in q.Ac])
        if len(cal)>50: q.bias=float(np.median(cal[-400:]))
        if time.time()-t0>hist[-1][0]+30: hist.append((time.time()-t0,q.total())); log and print("  %.0f s  %.1f  tried %d accepted %s saved %s bias %.3f"%(*hist[-1],tried,stats,{k:round(v,1) for k,v in kinds.items()},q.bias),flush=True)
    _,q.U,q.r,q.T,q.Ac=best; q.R=q.X-q.offv(q.U); q.pos(); return base,q.total(),tried,stats,kinds
