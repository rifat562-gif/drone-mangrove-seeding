import sys,os,re,glob,json,time,subprocess,numpy as np,pgd
G="./HGS-GVRP/"
def read(fn):
    t=open(fn).read().split(); g=lambda k:t[t.index(k)+2]; N,K,n,Q=int(g("DIMENSION")),int(g("VEHICLES")),int(g("GVRP_SETS")),float(g("CAPACITY")); a=t.index("NODE_COORD_SECTION")+1; xy=np.array(t[a:a+3*N],float).reshape(N,3)[:,1:]; a=t.index("GVRP_SET_SECTION")+1; cl=[]
    for c in range(n):
        assert int(t[a])==c+1; a+=1; z=[]
        while t[a]!="-1": z.append(int(t[a])-1); a+=1
        a+=1; cl.append(z)
    a=t.index("DEMAND_SECTION")+1; q=np.array(t[a:a+2*n],float).reshape(n,2)[:,1]; a=t.index("INTRA_CLUSTER_DISTANCE")+1; H=np.array(t[a:a+N*N],float).reshape(N,N); return N,K,n,Q,xy,cl,q,H
def inst(fn):
    """one option per possible LAST node of a cluster; the best first node and the path inside the cluster are folded into the cost (exact)"""
    N,K,n,Q,xy,cl,q,H=read(fn); d=np.rint(np.hypot(*(xy[:,None]-xy[None]).transpose(2,0,1))); D=max(map(len,cl)); C=np.full((n,n,D,D),1e6,np.float32); st=np.full((n,D),1e6); en=st.copy()
    for j,z in enumerate(cl):
        h=H[np.ix_(z,z)].copy(); h[h>10000]=1e6; m=len(z)
        if m==1: h[:]=0
        f=lambda src:(d[np.ix_(src,z)][:,:,None]+h[None]).min(1)
        st[j,:m]=f([0])[0]; en[j,:m]=d[z,0]
        for i,y in enumerate(cl):
            if i!=j: C[i,j,:len(y),:m]=f(y)
    return C,st,en,q,Q,K
def evalsol(routes,inst_):   # exact, independent: best entry/exit pairs for a given order
    C,st,en=inst_[:3]; tot=0
    for r in routes:
        f=st[r[0]].astype(float)
        for a,b in zip(r[:-1],r[1:]): f=(f[:,None]+C[a,b]).min(0)
        tot+=(f+en[r[-1]]).min()
    return tot
def rival(fn,tl,seed):
    s="/tmp/riv_%d.sol"%os.getpid(); 
    if os.path.exists(s): os.remove(s)
    subprocess.run([G+"hgs",fn,s,"-t",str(tl),"-seed",str(seed),"-cluvrp","1","-log","0","-it","1000000000"],stdout=subprocess.DEVNULL,timeout=tl*4+120); return open(s).read()
if __name__=="__main__":
    part,of,tl,out=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; F=sorted(glob.glob(G+"Problems/%s/*.gvrp"%sys.argv[5])); done={json.loads(l)["name"] for l in open(out)}; F=[f for f in F if os.path.basename(f)[:-5] not in done]; W=lambda f:(lambda c,n:(n/c)**4*c*c/1e6)(*map(int,re.search(r"C(\d+).*?N(\d+)",os.path.basename(f)).groups())) if "N" in os.path.basename(f) else 0; lo,hi=map(float,sys.argv[6:8]); F=[f for f in F if lo<=W(f)<hi]
    for k,fn in enumerate(F):
        if k%of!=part: continue
        nm=os.path.basename(fn)[:-5]
        if os.path.exists(out) and nm in open(out).read(): continue
        t=time.time(); I=inst(fn); o,r,it,h=pgd.solve(*I[:3],I[3],I[4],I[5],tl); v=evalsol(r,I); ok=sorted(x for z in r for x in z)==list(range(len(I[3]))) and all(I[3][z].sum()<=I[4]+1e-6 for z in r) and len(r)<=I[5]; 
        try: txt=rival(fn,tl,1)
        except Exception as e: print('RIVAL FAILED',nm,repr(e)[:80],flush=True); continue
        rr=[np.array([int(z) for z in l.split(":")[1].split()])-1 for l in txt.splitlines() if l.startswith("Route") and l.split(":")[1].split()]; c=float(re.search(r"Cost\s+([\d.]+)",txt).group(1)); 
        try: rv=evalsol(rr,I)
        except Exception as e: rv=None
        z=dict(name=nm,n=len(I[3]),D=I[0].shape[2],K=I[5],ours=round(float(v),1),ok=ok,flights=len(r),rival=c,rival_eval=rv,rival_flights=len(rr),iters=it,ours_last=float(h[-1][0]),sec=round(time.time()-t)); open(out,"a").write(json.dumps(z,default=float)+"\n"); print(z,flush=True)
