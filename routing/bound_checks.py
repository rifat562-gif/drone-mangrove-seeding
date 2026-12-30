"""Checks of the parts of the lower bound besides the leg table (dualtab.py): error of the linear offset in every cell on a finer grid, constant for far targets, service cost of the cells, and the programme for the cheapest flights against plain enumeration.   python bound_checks.py"""
import numpy as np
import free3 as F, polish as P
L=F.L
# 1. error of the linear offset inside every cell, on a grid of 61 x 61 points (the program uses 9 x 9 and adds 5 % + 2e-4)
for s,ft in F.FT.items():
    worst=np.zeros(F.NB)
    for q in range(F.D):
        b=F.PS[q]; r=np.linspace(F.LO[b],F.HI[b],61); a=F.AN[q]+np.linspace(-F.WD[b],F.WD[b],61); R,A=np.meshgrid(r,a); u=np.stack([R*np.cos(A),R*np.sin(A)],-1).reshape(-1,2)
        worst[b]=max(worst[b],np.hypot(*(F.offn(ft,u)-F.offn(ft,F.UV[q])-F.KR*(u-F.UV[q])).T).max())
    print(s,'cell error / margin used: max ratio %.4f'%(worst/F.EPS).max(),'eps in mm',np.round(F.EPS*L*1000,1),'smallest reserve mm %.2f'%((F.EPS-worst)*L*1000).min())
# 2. far targets: time >= distance - 0.53 (units V^2/A, V/A) for every pair of velocities and every direction
def G(ft,n,U):
    o=F.offn(ft,U)@n; a=U@n; return (o+.5*(1-a)**2).min(), (-o-.36*a+.5*(1-a)**2).min()
rr=np.linspace(0,1,201); th=np.linspace(0,2*np.pi,721); R,T=np.meshgrid(rr,th); U=np.stack([R*np.cos(T),R*np.sin(T)],-1).reshape(-1,2)
for s,ft in F.FT.items():
    v=[sum(G(ft,np.array([np.cos(t),np.sin(t)]),U)) for t in np.linspace(0,2*np.pi,361)]; print(s,'far constant: least value %.4f (used -0.54)'%min(v))
# 3. service cost: hit probability at the lowest speed of a band is the largest in it
for s,ft in F.FT.items():
    v=np.linspace(0,5,5001); p=np.array([float(P.p_of(ft,(x,0.))) for x in v]); print(s,'p falls with speed:',bool((np.diff(p)<=1e-15).all()),'p(0) %.4f p(5) %.4f'%(p[0],p[-1]),'coefficients',np.asarray(ft[2]))
# 4. constants
print('kappa %.4f s, kappa+delta %.4f s'%(F.KR*F.Tu,F.KS*F.Tu),'difference in units',round(F.KS-F.KR,6),'delta A/V',.6*3/5)
print('cells',F.D,'per band',F.NH)
# 5. cheapest flights for given prices: route in free4.c against plain enumeration on 300 small random problems
import ctypes as ct,itertools,numpy as np,sys
f=np.ctypeslib.ndpointer(np.float32,flags="C"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); h2=np.ctypeslib.ndpointer(np.uint16,flags="C"); u8=np.ctypeslib.ndpointer(np.uint8,flags="C"); i_,D_=ct.c_int,ct.c_double
G=ct.CDLL("./libfree4.so"); G.route.argtypes=[i_,i_,i_,i_,I,h2,h2,d,f,f,f,u8,i_,i_,f,f,d,i_,I,i_,I,d,d]; G.route.restype=D_
rng=np.random.default_rng(1); worst=0; nt=0
for rep in range(300):
    n,D,Q=int(rng.integers(3,7)),int(rng.integers(1,5)),int(rng.integers(2,6)); nb=int(rng.integers(1,n)); C=rng.integers(0,60000,(n,n,D,D)).astype(np.uint16)      # C[i,j,a,b]: leg from (i,a) to (j,b), in units of 1e-4
    W=rng.random((n,n)); np.fill_diagonal(W,9); nbr=np.ascontiguousarray(np.argsort(W,0)[:nb].T,np.int32); near=np.zeros((n,n),np.uint8); near[nbr,np.arange(n)[:,None]]=1
    Cn=np.empty((n,nb,D,D),np.uint16)
    for j in range(n):
        for u in range(nb): Cn[j,u]=C[nbr[j,u],j]
    rm=np.ascontiguousarray(Cn.min(3)); add=rng.uniform(0,1,D); lam=rng.uniform(0,6,n); st=rng.uniform(0,3,(n,D)).astype(np.float32); en=rng.uniform(0,3,(n,D)).astype(np.float32)
    cma=np.full((n,n,D),1e6,np.float32); cmb=cma.copy()
    for i in range(n):
        for j in range(n):
            if i!=j: v=C[i,j]*1e-4+add[None]; cma[i,j]=v.min(1); cmb[i,j]=v.min(0)
    cmin=np.ascontiguousarray(cmb.min(2)); r=np.zeros(Q+1); c=np.zeros((1,1,n),np.int32); val=np.zeros((1,1)); G.route(n,D,Q,nb,nbr,Cn,rm,add,cma,cmb,cmin,near,nb,1,st,en,lam,1,np.array([Q],np.int32),1,c,val,r)
    # enumeration: sequences of targets, neighbours differ, no i j i if the leg j->i is a near leg (the far legs may return); cells by exact minimisation; far legs with the weaker cost max(min over a, min over b)
    for l in range(1,Q+1):
        best=1e9
        if n**l>9000: continue
        for s in itertools.product(range(n),repeat=l):
            if any(s[k]==s[k+1] for k in range(l-1)): continue
            if any(s[k]==s[k+2] and near[s[k+1],s[k+2]] for k in range(l-2)): continue
            v=st[s[0]].astype(float)
            for k in range(1,l):
                i,j=s[k-1],s[k]; v=(v[:,None]+C[i,j]*1e-4+add[None]).min(0)
            best=min(best,(v+en[s[-1]]).min()-lam[list(s)].sum())
        allnear=nb==n-1; nt+=1; df=r[l]-best
        if allnear: worst=max(worst,abs(df)); assert abs(df)<2e-5,(rep,l,r[l],best)
        else: assert df<2e-5,(rep,l,r[l],best)          # with far legs the programme may only be lower
print('compared',nt,'values; largest difference when all legs are near legs %.1e'%worst)
