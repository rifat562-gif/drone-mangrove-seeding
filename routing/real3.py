"""The ten layouts from satellite images (Sentinel-2 blocks, 3 m grid; nobody has planted them): five blocks, all suitable spots or only the best height band.
Method (shortest routes + free velocities), search over orders and listed velocities + free velocities, lawnmower rows + free velocities, stopping drone.
Wind of the site toward the north-east (monsoon); the field is turned so that the wind blows along +x as in the tables.
python real3.py out.jsonl method|lawn|listed|stop[,..] Q[,Q] name[,name..]"""
import sys,os,gc,json,time,pickle,glob,numpy as np,rti,full as Fu,joint as J,fine as Fn,experiments as E
from safepool import SafePool
from sj import Light,route_dp
from stop_hgs import stop
D="../real_layouts/"
NAMES=[os.path.basename(f)[11:-4] for f in sorted(glob.glob(D+"real_block_*_grid.npy")+glob.glob(D+"real_block_*_precision.npy"))]
R45=np.array([[1.,1.],[-1.,1.]])/2**.5                                       # turns north-east into +x
def rs(a): return stop(*a)
def load(nm): Z=np.load(D+"real_block_%s.npy"%nm); return Z,Z@R45.T,("Chakaria" if nm.startswith("chak") else "Nijhum Dwip")
def state(X,b,site,cap,pool,both=True):
    """free velocities for given flights, each solved in both directions, the better one kept"""
    Q=[]; lam=J.LAM[0] if cap<=30 else J.LAM[1]
    for z in b:
        for w in ((list(z),list(z)[::-1]) if both else (list(z),)): p=np.vstack([[0,0],X[w],[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; Q.append((w,(X[w],t*4.,site,lam)))
    R=pool.map(Fu.tr,[q[1] for q in Q],chunksize=1); ft=J._ft(site); m=2 if both else 1; bb=[]; U=np.zeros((len(X),2)); T=[]; A=[]
    def val(x): s=(x[1]**2).sum(1); return float(np.sum(x[2])+lam*(-ft[2][1]*s-ft[2][2]*s*s).sum()) if x[0] else 1e9
    for k in range(len(b)):
        j=min(range(m),key=lambda i: val(R[m*k+i])); x=R[m*k+j]
        if not x[0]: return None
        w=Q[m*k+j][0]; bb.append(w); U[w]=x[1]; T.append(x[2]); A.append(x[5])
    return J.State(X,bb,U,site,cap,T,A)
def lawn(Z,cap):
    """rows of the 3 m grid flown to and fro, a new flight every cap seeds: rows along x or along y, from either side"""
    for ax in (0,1):
        r=np.round((Z[:,1-ax]-Z[:,1-ax].min())/3).astype(int)
        for rev in (1,-1):
            o=[]
            for k,v in enumerate(np.unique(r)[::rev]): i=np.flatnonzero(r==v); i=i[np.argsort(Z[i,ax])]; o+=[int(q) for q in (i if k%2==0 else i[::-1])]
            yield "%s%+d"%("xy"[ax],rev),[o[k:k+cap] for k in range(0,len(o),cap)]
def report(q,pool): ok,v,f,h=Fu.verify(q,pool); return dict(ok=bool(ok),final=float(v),flight=float(f),hits=float(h),k=len(q.r))
if __name__=="__main__":
    out,modes,caps=sys.argv[1],sys.argv[2].split(","),[int(c) for c in sys.argv[3].split(",")]; names=sys.argv[4].split(",") if len(sys.argv)>4 else NAMES; done={(r["name"],r["cap"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for nm in names:                                                         # a new pool for every case keeps the memory small
            Z,X,site=load(nm); n=len(X)
            for cap in caps:
                for m in modes:
                    if (nm,cap,m) in done: continue
                    t=time.time()
                    if m=="listed": import listed_half as LH; tl=.2*n; b=LH.search(X,site,cap,tl); gc.collect()
                    pool=SafePool(2)
                    if m=="stop": f,k=min(pool.map(rs,[(X,cap,max(10.,n/15),s) for s in (1,2)],chunksize=1)); p0=float(J.State(X[:1],[[0]],np.zeros((1,2)),site,cap,[np.ones(2)],[[]]).p0); r=dict(flight=f+1.8*n,hits=n*p0,k=k,final=f+1.8*n+180*k)
                    elif m=="lawn":
                        B=[(lambda q:(q.total(),nm_,q))(state(X,b,site,cap,pool)) for nm_,b in lawn(Z,cap)]; v,w,q=min(B,key=lambda z:z[0]); r=report(q,pool); r.update(rows=w,all=[(z[1],round(float(z[0]),1)) for z in B])
                    elif m=="method": rti.SEC=max(2.,n/30); q,r=rti.plan(X,site,cap,"restarts",.2*n,0,pool)
                    elif m=="listed":
                        q=state(X,b,site,cap,pool); r=report(q,pool); r.update(search=tl)
                    pool.p.terminate(); r.update(name=nm,n=n,cap=cap,mode=m,site=site,sec=round(time.time()-t)); open(out,"a").write(json.dumps(r,default=float)+"\n"); print({k:v for k,v in r.items() if k!="tries"},flush=True)
                    if m!="stop": pickle.dump((q.r,q.U,q.T,q.Ac),open("real_%s_%d_%s.pkl"%(nm,cap,m),"wb"))
