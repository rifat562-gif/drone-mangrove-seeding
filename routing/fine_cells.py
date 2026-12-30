"""Is the gap on small fields caused by the bound or by the plans?  The same bound on the 20-target fields with velocity cells of three sizes:
 0 merged : groups of four cells of the main partition (twice as wide in speed and in direction)
 1 main   : the 330 cells of the paper
 2 small  : every cell cut in four, 1,320 cells
In all three the displacement of a leg is tested exactly (supp3.cpp) and not in boxes.
python fine_cells.py tables | python fine_cells.py run"""
import sys,os,json,glob,time,ctypes as ct,numpy as np,free3 as F,polish as P,cert_b as K
f=np.ctypeslib.ndpointer(np.float32,flags="C"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); h2=np.ctypeslib.ndpointer(np.uint16,flags="C"); u8=np.ctypeslib.ndpointer(np.uint8,flags="C"); i_,D_=ct.c_int,ct.c_double
S3=ct.CDLL("./libsupp3.so"); S3.pairs3.argtypes=[i_,d]+[D_]+[i_]+[D_]*3+[f,f,I]; S3.build_fine.argtypes=[i_]*6+[I,d,d,I,I,I,d,d,D_,h2,I,f,f,I,i_,h2,h2]
GB=ct.CDLL("./libfree2big.so"); GB.route.argtypes=F.G.route.argtypes; GB.route.restype=D_
L,Tu,KR,KS=F.L,F.Tu,F.KR,F.KS
class Level:
    def __init__(q,small):
        if not small: q.HH=48; q.LO,q.HI=F.LO,F.HI; q.WD=F.WD; q.sb=F.PS.copy(); q.an=F.PH.copy(); q.par=np.arange(F.D,dtype=np.int32); q.SX=(.003,.0012,.006); q.TM=1.9; q.name="main"
        else:
            q.HH=192; q.LO=np.arange(20)/20; q.HI=q.LO+.05; q.WD=np.repeat(F.WD,2)/2; s=[];a=[];p=[]
            for c in range(F.D):
                nh=F.NH[F.PS[c]]; o=192//nh//4
                for b in (0,1):
                    for g in (-1,1): s.append(2*F.PS[c]+b); a.append((F.PH[c]*4+g*o)%192); p.append(c)
            q.sb,q.an,q.par=(np.array(z,np.int32) for z in (s,a,p)); q.SX=(.003,.0012,.006); q.TM=1.9; q.name="small"
        q.NB=len(q.LO); q.NM=(q.LO+q.HI)/2; q.D=len(q.sb); q.A=q.an*2*np.pi/q.HH; q.UV=np.stack([q.NM[q.sb]*np.cos(q.A),q.NM[q.sb]*np.sin(q.A)],1); o=np.zeros(q.NB)
        for ft in F.FT.values():
            for c in range(q.D):
                b=q.sb[c]; r=np.linspace(q.LO[b],q.HI[b],9); t=q.A[c]+np.linspace(-q.WD[b],q.WD[b],9); R,T=np.meshgrid(r,t); u=np.stack([R*np.cos(T),R*np.sin(T)],-1).reshape(-1,2); o[b]=max(o[b],np.hypot(*(F.offn(ft,u)-F.offn(ft,q.UV[c])-KR*(u-q.UV[c])).T).max())
        q.EPS=o*1.05+2e-4; h=q.HH//2+1; q.idx=np.full((q.NB,q.NB,h),-1,np.int32); q.pairs=[]
        for a in range(q.NB):
            for b in range(q.NB):
                ka=q.an[q.sb==a]; kb=q.an[q.sb==b]; k=np.unique((kb[None]-ka[:,None])%q.HH); k=np.unique(np.minimum(k,q.HH-k))
                for z in k: q.idx[a,b,z]=len(q.pairs); q.pairs.append((a,b,int(z)))
    def cell(q,b0,a0,b1,a1):
        c=[]
        for b in (b0,b1): c+=[q.LO[b]*np.cos(q.WD[b])-1e-6,q.HI[b]+1e-6,q.HI[b]*np.sin(q.WD[b])+1e-6]
        e0,e1=[np.cos(a0),np.sin(a0)],[np.cos(a1),np.sin(a1)]; return c+e0+e1+[q.NM[b0]*z for z in e0]+[q.NM[b1]*z for z in e1]+[KR,KS,q.EPS[b0]+q.EPS[b1]]
    def tables(q):
        MX=860; n=len(q.pairs); tb=np.lib.format.open_memmap("ctab/t3_%s.npy"%q.name,"w+",np.float32,(n,MX)); H=np.lib.format.open_memmap("ctab/h3_%s.npy"%q.name,"w+",np.float32,(n,MX,48)); nt=np.zeros(n,np.int32); t=time.time(); B=200
        for s in range(0,n,B):
            C=np.array([q.cell(a,0.,b,k*2*np.pi/q.HH) for a,b,k in q.pairs[s:s+B]]); m=len(C); x=np.zeros((m,MX),np.float32); y=np.zeros((m,MX,48),np.float32); z=np.zeros(m,np.int32); S3.pairs3(m,C,q.TM,MX,*q.SX,x,y,z); tb[s:s+m]=x; H[s:s+m]=y; nt[s:s+m]=z
            if s//B%5==0: print(q.name,s,n,round(time.time()-t),"s",nt.max(),np.isfinite(y).all(),flush=True)
        np.save("ctab/n3_%s.npy"%q.name,nt); tb.flush(); H.flush()
    def load(q): q.tb=np.load("ctab/t3_%s.npy"%q.name); q.H=np.load("ctab/h3_%s.npy"%q.name,mmap_mode=None); q.nt=np.load("ctab/n3_%s.npy"%q.name)
    def adds(q,ft,lam): p0=float(P.p_of(ft,(0.,0.))); return np.array([.6+lam*(p0-float(P.p_of(ft,(5*q.LO[b],0.)))) for b in q.sb])
    def pmax(q,b,ph): ph=np.abs((ph+np.pi)%(2*np.pi)-np.pi); c=np.where(ph<=q.WD[b],1.,np.cos(ph-q.WD[b])); return np.where(c>0,q.HI[b]*c,q.LO[b]*c)
    def base(q,R,A):
        """certified times from rest at the base to the run-in of every cell, and from every release back to rest"""
        n=len(R); out=[]; rest=[-1e-3,1e-3,1e-3]
        for w,Z in ((0,A),(1,-R)):
            r=np.hypot(Z[...,0],Z[...,1]); ph=np.arctan2(Z[...,1],Z[...,0])-q.A[None]; b=np.broadcast_to(q.sb,r.shape)
            if w==0: m=q.pmax(b,ph); v=r-KS*(m-q.NM[b]*np.cos(ph))-q.EPS[b]+.5+.5*(1-m)**2
            else: m=np.minimum(np.maximum(1-KR,-q.pmax(b,ph+np.pi)),q.pmax(b,ph)); v=r+KR*(m-q.NM[b]*np.cos(ph))-q.EPS[b]+.5+.5*(1-m)**2
            C=[];Q=[];J=np.argwhere(r<2.)
            for i,a in J:
                c=q.cell(q.sb[a],q.A[a],q.sb[a],q.A[a])
                if w==0: c[0:3]=rest; c[10:12]=[0.,0.]; c[14]=0.
                else: c[3:6]=rest; c[12:14]=[0.,0.]; c[15]=0.
                C.append(c); Q.append(Z[i,a])
            if len(J): v[J[:,0],J[:,1]]=K.certs(Q,C,cap=4.,res=.005)
            out.append(v*Tu-1e-3)
        return out
class Prob:
    """legs of one field at one level; parent = problem of the coarser level (its times stay valid)"""
    def __init__(q,lv,site,X,lam,parent):
        ft=F.FT[site]; q.lv=lv; q.n=n=len(X); q.D=lv.D; q.nb=n-1; add=lv.adds(ft,lam); R=np.ascontiguousarray(X[:,None]/L-F.offn(ft,lv.UV)); A=np.ascontiguousarray(R-.6*5/L*lv.UV); q.nbr=parent.nbr; q.near=parent.near; q.Cn=np.empty((n,n-1,q.D,q.D),np.uint16); q.rm=np.empty((n,n-1,q.D),np.uint16)
        S3.build_fine(n,q.D,parent.D,n-1,lv.HH,lv.NB,q.nbr,R,A,lv.sb,lv.an,lv.par,add,parent.add,Tu,parent.Cn,lv.idx,lv.tb,lv.H,lv.nt,lv.tb.shape[1],q.Cn,q.rm); s,e=lv.base(R,A); q.st=np.ascontiguousarray(np.maximum(s+add,parent.st-parent.add+add[None,:] if q.D==parent.D else (parent.st-parent.add)[:,lv.par]+add),np.float32); q.en=np.ascontiguousarray(np.maximum(e,parent.en[:,lv.par]),np.float32); q.add=add; q.dummy=np.zeros((n,n,1),np.float32)
def pool(p,g):
    """merge cells into groups g: a vehicle may leave with any velocity of the group in which it arrived"""
    m=g.max()+1; q=object.__new__(Prob); q.n,q.nb,q.D,q.nbr,q.near=p.n,p.nb,m,p.nbr,p.near; o=np.argsort(g,kind="stable"); c=np.r_[0,np.flatnonzero(np.diff(g[o]))+1]; q.Cn=np.ascontiguousarray(np.minimum.reduceat(np.minimum.reduceat(p.Cn[:,:,o][:,:,:,o],c,2),c,3)); q.rm=q.Cn.min(3).copy(); q.st=np.ascontiguousarray(np.minimum.reduceat(p.st[:,o],c,1)); q.en=np.ascontiguousarray(np.minimum.reduceat(p.en[:,o],c,1)); return q
def ev(q,Q,lam,far,us=None):
    c=np.zeros(q.n,np.int32); r=np.zeros(Q+1); z=np.zeros((1,),np.float32); GB.route(q.n,q.D,Q,q.nb,q.nbr,q.Cn,q.rm,z,z,q.near,q.nb if far else (us or q.nb),0,q.st,q.en,lam,c,r); return r,c
Prob.ev=ev; Prob.solve=F.Bound.solve
def groups():
    """main cells -> pairs of speed bands x pairs of directions"""
    k={}; return np.array([k.setdefault((F.PS[c]//2,int(F.PH[c]*F.NH[min(F.PS[c]//2*2,9)]//48)//2),len(k)) for c in range(F.D)])
if __name__=="__main__":
    if sys.argv[1]=="tables":
        for s in ((0,1) if len(sys.argv)<3 else (int(sys.argv[2]),)): l=Level(s); print(l.name,"cells",l.D,"pairs",len(l.pairs),"eps",l.EPS.round(4)); l.tables()
    else:
        L1,L2=Level(0),Level(1); L1.load(); L2.load(); g=groups(); print("groups",g.max()+1)
        for fn in sorted(glob.glob("../testset/instances/*_n20_c10_*.json")):
            J=json.load(open(fn)); s=json.load(open(fn.replace("instances","solutions")))["score"]; site="Chakaria" if "chakaria" in fn else "Nijhum Dwip"; X=np.array(J["targets"],float); t=time.time(); b0=F.Bound(site,X,J["weight"]); b0.D=F.D; b0.add=F.adds(F.FT[site],J["weight"]); ub=s-360.; lam=None; r=dict(name=J["name"],plan=s)
            p1=Prob(L1,site,X,J["weight"],b0); 
            for nm,p,tl in (("merged",pool(p1,g),40),("main",p1,60),("small",None,400)):
                if p is None: p=Prob(L2,site,X,J["weight"],p1)
                m,o,lam,it,_=p.solve(10,ub,tl,lam=lam,warm=lam is not None); r[nm]=float(m); r[nm+"_cells"]=int(p.D); r[nm+"_flights"]=min(o,key=o.get); print(nm,p.D,round(m,2),"gap %.2f%% flights only %.1f%%"%(100*(1-m/s),100*(s-m)/(s-360)),it,round(time.time()-t),"s",flush=True)
            open("finecells.jsonl","a").write(json.dumps(r)+"\n")
