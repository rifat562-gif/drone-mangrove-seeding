"""Lower bound for ANY speed (0-5 m/s), ANY heading and ANY steering. python free2.py table | python free2.py run SITE SEED CAP SECONDS"""
import sys, os, time, json, ctypes as ct, numpy as np, polish as P, experiments as E, cert_b as K
d=np.ctypeslib.ndpointer(np.float64,flags="C"); f=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); h2=np.ctypeslib.ndpointer(np.uint16,flags="C"); u8=np.ctypeslib.ndpointer(np.uint8,flags="C"); i,D_=ct.c_int,ct.c_double
S=ct.CDLL("./libsupp2.so"); S.pairs.argtypes=[i,d,i,D_,D_,i,D_,f]; G=ct.CDLL("./libfree2.so"); G.set_cells.argtypes=[h2,i,i,D_]+[d]*5; G.base_far.argtypes=[i,i,D_,D_,i]; G.base_far.restype=D_; G.legs.argtypes=[i,I,I,I,I,d,d]
G.build_min.argtypes=[i,i,d,d,I,I,d,D_,d,u8,f,f]; G.build_near.argtypes=[i,i,i,I,d,d,I,I,d,D_,h2,h2]; G.route.argtypes=[i,i,i,i,I,h2,h2,f,f,u8,i,i,f,f,d,I,d]; G.route.restype=D_
NB=10; LO=np.arange(NB)/NB; HI=LO+1/NB; NM=(LO+HI)/2; NH=np.array([6,12,24,24,24,48,48,48,48,48]); WD=np.pi/NH; NG,WG,TM=416,2.6,2.3; KR,KS=.55,.91
PS=np.concatenate([[b]*NH[b] for b in range(NB)]).astype(np.int32); PH=np.concatenate([np.arange(NH[b])*(48//NH[b]) for b in range(NB)]).astype(np.int32); D=len(PS); AN=PH*np.pi/24; UV=np.stack([NM[PS]*np.cos(AN),NM[PS]*np.sin(AN)],1); L,Tu=25/3,5/3
FT={s:P.fit(u) for s,u in E.SITES.items()}
def offn(ft,u): return np.stack([np.asarray(z)*np.ones(u.shape[:-1]) for z in P.off_of(ft,(u[...,0]*5,u[...,1]*5))],-1)/L
def eps():
    o=np.zeros(NB)
    for ft in FT.values():
        for q in range(D):
            b=PS[q]; r=np.linspace(LO[b],HI[b],9); a=AN[q]+np.linspace(-WD[b],WD[b],9); R,A=np.meshgrid(r,a); u=np.stack([R*np.cos(A),R*np.sin(A)],-1).reshape(-1,2); o[b]=max(o[b],np.hypot(*(offn(ft,u)-offn(ft,UV[q])-KR*(u-UV[q])).T).max())
    return o*1.05+2e-4
EPS=eps()
def cell(b0,a0,b1,a1):
    c=[]
    for b in (b0,b1): c+=[LO[b]*np.cos(WD[b])-1e-6,HI[b]+1e-6,HI[b]*np.sin(WD[b])+1e-6]
    e0,e1=[np.cos(a0),np.sin(a0)],[np.cos(a1),np.sin(a1)]; return c+e0+e1+[NM[b0]*z for z in e0]+[NM[b1]*z for z in e1]+[KR,KS,EPS[b0]+EPS[b1]]
def table():
    T=np.lib.format.open_memmap("ctab/free3.npy","w+",np.uint16,(NB,NB,25,NG,NG)); t=time.time()
    for a in range(NB):
        for b in range(NB):
            o=np.empty((25,NG,NG),np.float32); S.pairs(25,np.ascontiguousarray([cell(a,0.,b,k*np.pi/24) for k in range(25)]),48,.03,TM,NG,WG,o); T[a,b]=np.floor(o*1000)
        print(a,round(time.time()-t),"s",flush=True)
    T.flush()
_T=None
def load():
    global _T
    if _T is None: _T=np.load("ctab/free3.npy"); G.set_cells(_T,NB,NG,WG,LO,HI,NM,WD,EPS)
def adds(ft,lam): p0=float(P.p_of(ft,(0.,0.))); return np.array([.6+lam*(p0-float(P.p_of(ft,(5*LO[b],0.)))) for b in PS])
def base(R,A,add):
    n=len(R); st=np.empty((n,D),np.float32); en=st.copy(); C=[];Q=[];J=[]; rest=[-1e-3,1e-3,1e-3]
    for i in range(n):
        for a in range(D):
            x=G.base_far(PS[a],PH[a],A[i,a,0],A[i,a,1],1); y=G.base_far(PS[a],PH[a],-R[i,a,0],-R[i,a,1],0); st[i,a]=x*Tu+add[a]; en[i,a]=y*Tu
            for w,v in ((0,x),(1,y)):
                if v<0:
                    c=cell(PS[a],AN[a],PS[a],AN[a])
                    if w==0: c[0:3]=rest; c[10:12]=[0.,0.]; c[14]=0.
                    else: c[3:6]=rest; c[12:14]=[0.,0.]; c[15]=0.
                    C.append(c);Q.append(A[i,a] if w==0 else -R[i,a]);J.append((w,i,a))
    if J:
        for (w,i,a),v in zip(J,K.certs(Q,C,cap=4.,res=.005)*Tu):
            if w==0: st[i,a]=v+add[a]
            else: en[i,a]=v
    return st-1e-3,en-1e-3
class Bound:
    def __init__(q,site,X,lam,nb=22):
        load(); ft=FT[site]; q.n=n=len(X); add=adds(ft,lam); R=np.ascontiguousarray(X[:,None]/L-offn(ft,UV)); A=np.ascontiguousarray(R-.6*5/L*UV); q.cma=np.empty((n,n,D),np.float32); q.cmb=q.cma.copy(); Y=np.ascontiguousarray(X/L); W=np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)); full=np.zeros((n,n),np.uint8); np.put_along_axis(full,np.argsort(W,0)[:min(56,n)],1,0); G.build_min(n,D,R,A,PS,PH,add,Tu,Y,full,q.cma,q.cmb); cm=q.cma.min(2)
        q.nb=nb=min(nb,n-1); q.nbr=np.ascontiguousarray(np.argsort(cm,0)[:nb].T,np.int32); q.near=np.zeros((n,n),np.uint8); q.near[q.nbr,np.arange(n)[:,None]]=1; q.Cn=np.empty((n,nb,D,D),np.uint16); q.rm=np.empty((n,nb,D),np.uint16); G.build_near(n,D,nb,q.nbr,R,A,PS,PH,add,Tu,q.Cn,q.rm); q.st,q.en=base(R,A,add)
    def ev(q,Q,lam,far,use=None): c=np.zeros(q.n,np.int32); r=np.zeros(Q+1); G.route(q.n,D,Q,q.nb,q.nbr,q.Cn,q.rm,q.cma,q.cmb,q.near,use or q.nb,int(far),q.st,q.en,lam,c,r); return r,c
    def solve(q,Q,ub,tl,th=.15,lam=None,use=10,log=False,warm=False):
        n=q.n; Kk=n//Q; lam=np.full(n,ub/n) if lam is None else lam.copy(); it=0; t0=time.time()
        for ph,(far,us,share) in enumerate(((False,use,0. if warm else .3),(True,None,1.))):          # first the nearest seeds only, then every leg
            best,bl,bad,av=-1e9,lam.copy(),0,np.zeros(n); th=th if ph==0 else .1; near=None
            while time.time()-t0<tl*share and th>1e-3:
                r,c=q.ev(Q,lam,far,us); lb=lam.sum()+Kk*r[Q]; g=1.-Kk*c; it+=1
                if lb>best+1e-4: best,bl,bad=lb,lam.copy(),0; th*=1.03
                else:
                    bad+=1
                    if bad>=5: th*=.65; bad=0; lam=bl.copy(); av[:]=0; continue
                av=.75*av+.25*g; lam=lam+th*max(ub-lb,1.)/max((av**2).sum(),1e-9)*av*.25
                if log and it%10==1: print("  ",ph,it,round(best+180*Kk,1),"%.4f"%th,round(time.time()-t0),"s",flush=True)
            lam=bl.copy()
        t=time.time(); r,_=q.ev(Q,bl,True); out={}
        for k in range(Kk,Kk+4):
            if k==Kk: out[k]=bl.sum()+Kk*r[Q]+180*Kk
            else: l=np.arange(1,Q+1); out[k]=max(bl.sum()+n*c+k*(r[1:]-c*l).min()+180*k for c in np.linspace(-6,6,481))
        return min(out.values()),out,bl,it,best+180*Kk
if __name__=="__main__":
    if sys.argv[1]=="table": print("poses",D,"eps",EPS.round(4)); table()
    else:
        site,seed,cap,tl=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); t=time.time(); lm=12.5 if cap==30 else 6.4; b=Bound(site,E.field(seed),lm); ts=time.time()-t; fn="lamf2_%s_%d_%d.npy"%(site[:4],seed,cap); l0=np.load(fn) if os.path.exists(fn) else None
        if l0 is None:
            q="lamfree_%s_%d_%d.npy"%(site[:4],seed,cap); l0=np.load(q) if os.path.exists(q) else None
        m,o,lam,it,near=b.solve(cap,{30:930,100:640}[cap],tl,lam=l0,log=True,warm=l0 is not None); np.save(fn.replace("lamf2","lamf3"),lam); r=dict(site=site,seed=seed,cap=cap,bound=float(m),flights={k:float(v) for k,v in o.items()},near=float(near),iters=it,setup=round(ts),sec=round(time.time()-t)); open("free3.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
