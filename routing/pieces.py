"""How much does the flight time depend on the number of pieces of constant acceleration per leg?  The paper uses 16.
Flights of the final plans of the first ten random fields at Chakaria (order fixed): the first three flights per field with a tank of 30 and the first one with a tank of 100.  Every flight is solved again with 8, 16, 32 and 64 pieces per leg, free velocities, run-in 0.6 s, the objective and the settings of the paper.
The start is the solution with 16 pieces, cut into the new number of pieces (or their means), and for each number also a second start from the usual quick guess;  the better one counts.
A motion with 16 pieces is also a motion with 32 or 64 pieces, so the exact optimum can only fall when the number is doubled.     python pieces.py  -> pieces.jsonl"""
import json,os,pickle,sys,time,numpy as np,experiments as E,joint as J,wnlp as W,wfat2 as F,polish as P
LAM={30:12.5,100:6.4}; NS=(8,16,32,64); z0=(np.zeros(2),np.zeros(2)); QG=W.qguess
def resample(a,n):
    a=np.asarray(a); m=len(a); return a if m==n else np.repeat(a,n//m,0) if n>m else a.reshape(n,m//n,2).mean(1)
def solve(X,U,T,Ac,ft,lam,n,off):
    F.N=n; best=None
    for warm in (1,0):
        if warm: it=iter(zip(T,Ac)); W.qguess=lambda d,a,b: (lambda t,q:(float(t),resample(q,n)))(*next(it))
        else: W.qguess=lambda d,a,b: (lambda t,q:(t,resample(q,n)))(*QG(d,a,b))
        try: r=F.solve(X,z0,z0,U*(1 if warm else .9999),ft,lam,off,{"max_iter":600,"tol":1e-6})
        finally: W.qguess=QG
        if r[0]<1e8 and (best is None or r[0]<best[0]-1e-9): best=r+(warm,)
    return best
if __name__=="__main__":
    out="pieces.jsonl"; done={(r["cap"],r["seed"],r["flight"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); ft=J._ft("Chakaria"); off=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1)
    for cap,nf in ((30,3),(100,1)):
        for sd in range(10):
            r,U,T,Ac=pickle.load(open("cr_main3_C_%d_%d.pkl"%(cap,sd),"rb")); X=E.field(sd)
            for k in range(nf):
                if (cap,sd,k) in done: continue
                t0=time.time(); z=list(map(int,r[k])); q={}
                for n in NS:
                    b=solve(X[z],np.asarray(U)[z],T[k],Ac[k],ft,LAM[cap],n,off)
                    if b is not None: q[n]=(float(b[0]),float(b[2].sum()+.6*len(z)),b[-1])
                    F._c.clear()
                R=dict(cap=cap,seed=sd,flight=k,n=len(z),stored=float(np.sum(T[k])+.6*len(z)),objective={n:v[0] for n,v in q.items()},time={n:v[1] for n,v in q.items()},warm={n:v[2] for n,v in q.items()},sec=round(time.time()-t0)); open(out,"a").write(json.dumps(R)+"\n"); print(R,flush=True)
