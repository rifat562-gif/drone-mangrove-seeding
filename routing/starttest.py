"""Which start is better when the velocities are freed?  Random short windows of flights (the two or three changed targets and two more on each side, states fixed at both ends), taken from random moves on the plans of the main fields.
Start A: every leg gets the straight-line time at top speed plus 0.04 s (usually not flyable).  Start B: every leg gets a duration in which it can be flown.  Both start from the same listed velocities.
Best known value: the best of ten solves (both kinds of start from five sets of listed velocities).   python starttest.py [windows per plan]"""
import sys,json,pickle,time,numpy as np,joint as J,wfat as WF,polish as P,experiments as E,fine as Fn
from safepool import SafePool
def work(a):
    X,L,R,US,site,lam=a; ft=J._ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); o=[]
    for U in US:
        for slow in (False,True):
            t=time.time()
            try: f=WF.solve(X,L,R,U,ft,lam,offv,slow=slow)[0]
            except Exception: f=1e9
            o.append((float(f),time.time()-t))
    return o
if __name__=="__main__":
    m=int(sys.argv[1]) if len(sys.argv)>1 else 60; rng=np.random.default_rng(0); z0=np.zeros(2); out=[]
    with SafePool(2) as pool:
        for site in ("Chakaria","Nijhum Dwip"):
            for cap in (30,100):
                for sd in (0,1):
                    r,U,T,Ac=pickle.load(open("rti_main_%s_%d_%d_restarts.pkl"%(site[0],cap,sd),"rb")); q=J.State(E.field(sd),r,U,site,cap,T,Ac); W=[]
                    while len(W)<m:
                        M=J.moves(q,int(rng.integers(300))); z=J.wins(q,M[rng.integers(len(M))])
                        if z is None: continue
                        w=z[0][rng.integers(len(z[0]))]
                        if 3<=len(w[0])<=9: W.append(w)
                    H=[q.dp([(list(w[0]),w[1],w[2]) for w in W],J.H60,jit=0. if k==0 else rng.normal(0,.05,len(J.H60)) if False else .05*k*rng.normal(0,1,120))[1] for k in range(5)]
                    A=[(q.X[w[0]],(z0,z0) if w[1] is None else (q.R[w[1]],q.U[w[1]]),(z0,z0) if w[2] is None else (q.R[w[2]]-.6*q.U[w[2]],q.U[w[2]]),[5*Fn.ALLV[h[j][:len(w[0])]] for h in H],site,q.lam) for j,w in enumerate(W)]
                    out+=pool.map(work,A,chunksize=4); print(site,cap,sd,len(out),flush=True)
    F=np.array([[x[0] for x in o] for o in out]); S=np.array([[x[1] for x in o] for o in out]); ok=F.min(1)<1e8; F=F[ok]; S=S[ok]; b=F.min(1); res=dict(windows=int(ok.sum()),mean_targets=None)
    for tol in (.001,.01,.05): res["short_%g"%tol]=float((F[:,0]<=b+tol).mean()); res["flyable_%g"%tol]=float((F[:,1]<=b+tol).mean())
    res.update(short_all=float((F[:,0::2]<=b[:,None]+.01).mean()),flyable_all=float((F[:,1::2]<=b[:,None]+.01).mean()),short_ms=float(1000*np.median(S[:,0])),flyable_ms=float(1000*np.median(S[:,1])),short_loss=float((np.minimum(F[:,0],b+5)-b).mean()),flyable_loss=float((np.minimum(F[:,1],b+5)-b).mean()),short_fail=float((F[:,0]>1e8).mean()),flyable_fail=float((F[:,1]>1e8).mean())); json.dump(res,open("starttest.json","w"),indent=1); print(json.dumps(res,indent=1))
