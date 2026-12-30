"""Same total time, three uses of it.  restarts: many starts, each fine-tuned, best kept.  joint: one start, then the joint stage.  mix: starts for a third of the time, joint stage from the best."""
import sys,json,time,os,numpy as np,joint as J,polish as P,replay as Rp,fine as Fn,pg3 as pg,experiments as E,multiprocessing as mp,pickle
from adaptive import COARSE
from safepool import SafePool
def tr(a):
    import wfat as F,wnlp as W
    X,U0,site,lam=a; ft=J._ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); z=(np.zeros(2),np.zeros(2))
    for f in (.8,1.02,.2):
        W.FAC[1]=f; v,u,T,vio,ac=F.solve(X,z,z,U0*.9999,ft,lam,offv,{"max_iter":400})
        if v<1e8: return True,u,T,0,0,ac
    return False,None,None,0,0,None
class Start:
    def __init__(q,site,cap,X): q.site,q.cap,q.X=site,cap,X; q.lam=J.LAM[0] if cap<=30 else J.LAM[1]; ft=J._ft(site); off,add,p0=Fn.seed_tables(E.SITES[site],q.lam,ft); q.pose=np.tile(COARSE,(len(X),1)); q.I=pg.Inst(X,*Fn.build(X,q.pose,off,add),cap,900.,180.); q.s0=min(pg.initial_solutions(q.I).values(),key=lambda z:z[0])[1]
    def go(q,sd,tl,pool):
        o,b,_,_=pg.ils(q.I,q.s0,tl,seed=sd,temp0=2.); b=[list(map(int,z)) for z in b]; J_=[]
        for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); J_.append((q.X[z],5*Fn.ALLV[q.pose[z,h]],q.site,q.lam))
        r=pool.map(tr,J_,chunksize=1); 
        if not all(x[0] for x in r): return None
        U=np.zeros((len(q.X),2))
        for z,x in zip(b,r): U[z]=x[1]
        return J.State(q.X,b,U,q.site,q.cap,[x[2] for x in r],[x[5] for x in r])
def fin(a):
    import wnlp as W,wfat as F
    X,U,T,Ac,site,lam=a; ft=J._ft(site); offv=lambda U: np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1); z=(np.zeros(2),np.zeros(2)); best=None
    def look(u,t,ac): c=Rp.replay(dict(leg=t,acc=ac),X,E.SITES[site]); ok=c["amax"]<3.003 and c["vmax"]<5.005 and c["miss"]<.02 and c["home"]<.02 and c["vend"]<.02; s=(u**2).sum(1); return ok,np.sum(t)+.6*len(X),float((ft[2][0]+ft[2][1]*s+ft[2][2]*s*s).sum()),u,t,ac,{k:round(float(v),4) for k,v in c.items()}
    r=look(*W.full(X,U,T,Ac,ft,lam)); s=look(U,np.array(T),np.array(Ac)); c=lambda x: x[1]-lam*x[2]          # s: the stored plan as it is
    if r[0] and not (s[0] and c(s)<c(r)-.5): return r                                                         # the tight solve can end in a worse local solution
    if s[0]: return s
    W.FAC[1]=.8; v,u,t,vio,ac=F.solve(X,z,z,U*.9999,ft,lam,offv,{"max_iter":400}); return look(u,t,ac)
def verify(q,pool):
    """every flight solved once more as a whole from the stored plan, then flown again from its accelerations by the physics replay"""
    r=pool.map(fin,[(q.X[z],q.U[z],q.T[k],q.Ac[k],q.site,q.lam) for k,z in enumerate(q.r)],chunksize=1); bad=[x[6] for x in r if not x[0]]
    if bad: print("BAD",bad,flush=True)
    return all(x[0] for x in r),sum(x[1]-q.lam*x[2] for x in r)+q.lam*q.p0*len(q.X)+180*len(q.r),sum(x[1] for x in r),sum(x[2] for x in r)
if __name__=="__main__":
    SX=int(os.environ.get("SEEDX","0")); TAG=os.environ.get("TAG",""); B=float(sys.argv[1]); ils=float(sys.argv[2]); out=sys.argv[3]; modes=sys.argv[4].split(","); temp=.3
    done={(r["site"],r["cap"],r["seed"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    with SafePool(2) as pool:
        for a in sys.argv[5:]:
            site,cap,sd=a.split(","); cap,sd=int(cap),int(sd); site={"C":"Chakaria","N":"Nijhum Dwip"}[site]; X=E.field(sd); S=Start(site,cap,X)
            for m in modes:
                if (site,cap,sd,m) in done: continue
                t=time.time(); best=None; k=0; tr_=[]
                while True:
                    q=S.go(sd*100+k+SX*10000,ils,pool); k+=1
                    if q is not None: tr_.append(round(q.total(),1)); best=q if best is None or q.total()<best.total() else best
                    el=time.time()-t; lim={"once":0,"joint":0,"mix":B/3,"restarts":B}[m]
                    if best is not None and el+(el/k)*.5>lim: break
                s0=best.total(); info=None
                if m in ("joint","mix"): info=J.run(best,B-(time.time()-t),np.random.default_rng(sd+1000*SX),pool,temp=temp,log=False)[2:4]
                el=time.time()-t; ok,v,f,h=verify(best,pool); info=str(info)+' stuck %d'%pool.stuck; z=dict(sx=SX,lams=J.LAM,site=site,cap=cap,seed=sd,mode=m,start=round(s0,2),state=round(best.total(),2),final=round(v,2),ok=ok,flight=f,hits=h,k=len(best.r),starts=tr_,sec=round(el),info=str(info)); open(out,"a").write(json.dumps(z,default=float)+"\n"); print(z,flush=True)
                pickle.dump((best.r,best.U,best.T,best.Ac),open("fin%s_%s_%d_%d_%s.pkl"%(TAG,site[:4],cap,sd,m),"wb"))
