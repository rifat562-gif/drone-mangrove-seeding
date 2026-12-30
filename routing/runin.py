"""Another run-in before the release than 0.6 s.  The hit probability is kept, only the flights change.  Method (corner search with the price for that run-in), shortest routes with the same computing time and, on the satellite layouts, rows.
python runin.py random out.jsonl 0.3,0.6,1,1.5 30,100            fields 0 and 1 at both sites (the four fields flown in PX4), 60 s
python runin.py layout out.jsonl 1 100 [name,..]                 satellite layouts, 0.2 s per target
Every plan is flown again from its accelerations with the full fall model (check)."""
import sys,os,json,time,pickle,numpy as np,gen as Q,joint as J,price,cornertab as C,experiments as E,seeding_sim as S
from safepool import SafePool
from hg import hgs
from cr import KAPPA
def go(a):          # named like this in cr.py too: safepool.py sets no time limit for it
    X,T,cap,th,ti,s=a; _,b=hgs((X,cap,th,s)); b=[list(map(int,z)) for z in b if len(z)]; K=-(-len(X)//cap); I=C.Inst(X,T,5.); _,r,_=I.ils([list(z) for z in b]+[[] for _ in range(K-len(b))],cap,ti,s); return b,[list(map(int,z)) for z in r if len(z)]
class Case:
    def __init__(q,X,site,cap,dl,pool): q.X,q.site,q.cap,q.dl,q.pool=X,site,cap,dl,pool; q.ft=J._ft(site); q.lam=J.LAM[0] if cap<=30 else J.LAM[1]
    def free(q,b):
        """free velocities, direction of every flight from the listed velocities: (objective with turnarounds, plan)"""
        b,H=Q.start_light(q.X,b,q.ft,q.lam,q.dl); t=Q.tune(q.X,b,H,q.site,q.ft,q.lam,q.pool,q.dl); return None if t is None else (t[0]+180*len(b),b,t[2],t[3],t[4])
    def both(q,b):
        """as real3.state: every flight solved in both directions from the direction of its neighbours"""
        W=[]; o=[]
        for z in b:
            for w in (list(z),list(z)[::-1]): p=np.vstack([[0,0],q.X[w],[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; o.append(w); W.append((q.X[w],t*4.,q.site+str(q.dl),q.ft,q.lam,q.dl))
        R=q.pool.map(Q.tr,W,chunksize=1); val=lambda x: float(np.sum(x[2])+Q.pen(q.ft,q.lam,x[1]).sum()) if x[0] else 1e9; bb=[]; U=np.zeros((len(q.X),2)); T=[]; A=[]
        for k in range(len(b)):
            j=min((0,1),key=lambda i: val(R[2*k+i])); x=R[2*k+j]
            if not x[0]: return None
            w=o[2*k+j]; bb.append(w); U[w]=x[1]; T.append(x[2]); A.append(x[5])
        return float(sum(np.sum(t) for t in T)+q.dl*len(q.X)+Q.pen(q.ft,q.lam,U).sum()+180*len(b)),bb,U,T,A
    def check(q,p):
        """fly the plan from its accelerations: limits, landing points with the full fall model, return to the base"""
        _,b,U,T,Ac=p; u10=E.SITES[q.site]; c=dict(E.base_cfg(),ball_density=E.PAY["density"]); t=0.; am=vm=miss=end=0.; hit=0.
        for z,Tk,Ak in zip(b,T,Ac):
            P=np.zeros(2); v=np.zeros(2)
            for k,(d,A) in enumerate(zip(Tk,Ak)):
                h=d/len(A); t+=d
                for a in A: am=max(am,np.hypot(*a)); P=P+v*h+.5*a*h*h; v=v+a*h; vm=max(vm,np.hypot(*v))
                if k<len(z): P=P+q.dl*v; t+=q.dl; o=S.fall_offsets(5.,np.hypot(*v),np.array([np.arctan2(v[1],v[0])]),np.zeros(1),u10,np.zeros((1,2)),mass=E.PAY["mass"],cfg=c)[0]; miss=max(miss,np.hypot(*(P+o-q.X[z[k]]))); s=v@v; hit+=float(q.ft[2][0]+q.ft[2][1]*s+q.ft[2][2]*s*s)
            end=max(end,np.hypot(*P),np.hypot(*v))
        return dict(ok=bool(am<3.003 and vm<5.005 and miss<.02 and end<.02),flight=float(t),hits=float(hit),k=len(b),miss=float(miss))
def method(q,B,seed):
    n=len(q.X); T=price.table(KAPPA[q.site],q.dl); th=B/12; ti=B-th-.02*n; R=q.pool.map(go,[(q.X,T,q.cap,th,ti,1000*seed+i+1) for i in range(2)],chunksize=1); P=[(w,q.free(r)) for b,c in R for w,r in (("search",c),("start",b))]; P=[p for p in P if p[1] is not None]; w,p=min(P,key=lambda z:z[1][0]); return p,dict(kept=w,tries=[(x,round(y[0],2)) for x,y in P])
def shortest(q,B,seed,sec):
    t=time.time(); P=[]; k=0
    while True:
        for _,b in q.pool.map(hgs,[(q.X,q.cap,sec,1000*seed+k+i+1) for i in range(2)],chunksize=1): P.append(q.free([list(map(int,z)) for z in b if len(z)]))
        k+=2; el=time.time()-t
        if el+el/(k/2)*.5>B: break
    P=[p for p in P if p is not None]; return min(P,key=lambda z:z[0]),dict(tries=[round(p[0],2) for p in P])
def rows(q,Z):
    from real3 import lawn
    P=[(w,q.both(b)) for w,b in lawn(Z,q.cap)]; w,p=min([x for x in P if x[1] is not None],key=lambda z:z[1][0]); return p,dict(rows=w,tries=[round(x[1][0],2) for x in P if x[1] is not None])
if __name__=="__main__":
    kind,out=sys.argv[1:3]; DL=[float(x) for x in sys.argv[3].split(",")]; CAP=[int(x) for x in sys.argv[4].split(",")]; done={(r["name"],r["cap"],r["run"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); J_=[]
    if kind=="random": J_=[("%s_%d"%(s[0],sd),s,E.field(sd),None,sd) for s in ("Chakaria","Nijhum Dwip") for sd in (0,1)]
    else:
        from real3 import NAMES,load
        for nm in (sys.argv[5].split(",") if len(sys.argv)>5 else NAMES): Z,X,site=load(nm); J_.append((nm,site,X,Z,1))
    for dl in DL:
        for nm,site,X,Z,sd in J_:
            for cap in CAP:
                for m in ("method","shortest")+(("rows",) if Z is not None else ()):
                    if (nm,cap,dl,m) in done: continue
                    t=time.time(); n=len(X)
                    with SafePool(2) as pool:
                        q=Case(X,site,cap,dl,pool); p,i=method(q,.2*n,sd) if m=="method" else shortest(q,.2*n,sd if Z is None else 0,10. if Z is None else max(2.,n/30)) if m=="shortest" else rows(q,Z)
                    r=dict(name=nm,site=site,n=n,cap=cap,run=dl,mode=m,final=p[0],**q.check(p),**i,sec=round(time.time()-t)); open(out,"a").write(json.dumps(r,default=float)+"\n"); pickle.dump(p,open("runin_%s_%d_%g_%s.pkl"%(nm,cap,dl,m),"wb")); print({k:v for k,v in r.items() if k!="tries"},flush=True)
