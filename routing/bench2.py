"""Best plans for the free test set with the final planner. usage: bench2.py mangrove|sensor"""
import sys,json,os,time,glob
kind=sys.argv[1]; sys.path.insert(0,"."); 
if kind=="sensor": sys.path.insert(0,"./v10")
sys.path.insert(0,"../testset")
import numpy as np,pickle,joint as J,wnlp as W,wfat as F,polish as P,fine as Fn,pg3 as pg,check as K,multiprocessing as mp
from adaptive import COARSE
from safepool import SafePool
V=10. if kind=="sensor" else 5.; B="../testset/"
def ftof(I): ex=[tuple(z) for z in I["offset_powers"]]; s=np.array([V**(i+j) for i,j in ex]); co=np.stack([np.array(I["offset_x"])/s,np.array(I["offset_y"])/s],1); p=I["p_hit"]; return ex,co,np.array([p[0],p[1]/V**2,p[2]/V**4])
def offv(ft,U): return np.stack([np.asarray(z)*np.ones(len(U)) for z in P.off_of(ft,(U[:,0],U[:,1]))],1)
def whole(a):
    X,U0,key,lam=a; ft=J._F[key]; z=(np.zeros(2),np.zeros(2))
    for f in (.8,1.02,.2):
        W.FAC[1]=f; v,u,T,vio,ac=F.solve(X,z,z,U0*.9999,ft,lam,lambda U:offv(ft,U),{"max_iter":400})
        if v<1e8: return u,T,ac
def fin(a): X,U,T,Ac,key,lam=a; return W.full(X,U,T,Ac,J._F[key],lam)
def pack(I,q,pool):
    fl=[]
    r=pool.map(fin,[(q.X[z],q.U[z],q.T[k],q.Ac[k],q.site,q.lam) for k,z in enumerate(q.r)],chunksize=1)
    for k,z in enumerate(q.r):
        for u,t,ac in (r[k],(q.U[z],q.T[k],np.array(q.Ac[k]))):
            f=dict(targets=z,legs=[dict(time=round(float(x),7),acc=np.round(y,6).tolist()) for x,y in zip(t,ac)]); c=K.check(dict(I,targets=q.X[z].tolist()),dict(flights=[dict(f,targets=list(range(len(z))))]),.04)
            if not c["errors"]: break
        fl.append(f)
    s=dict(instance=I["name"],method="short searches on 36 listed speeds/directions, fine-tuning, joint improvement of order, speeds and directions",flights=fl); c=K.check(I,s); s["score"]=round(c["score"],3); return s,c
def go(I,pool,tl):
    X=np.array(I["targets"]); n=len(X); ft=J._F[I["name"]]; lam=I["weight"]; off=np.array([K.offset(I,V*v) for v in Fn.ALLV]); p0=I["p_hit"][0]; add=np.array([.6+lam*(p0-K.p_hit(I,V*v)) for v in Fn.ALLV]); pose=np.tile(COARSE,(n,1)); S=pg.Inst(X,*Fn.build(X,pose,off,add,V,3.),I["capacity"],900.,180.,K=min(15,n-1)); s0=min(pg.initial_solutions(S).values(),key=lambda z:z[0])[1]; t0=time.time(); best=None; k=0
    while time.time()-t0<tl/3:
        o,b,_,_=pg.ils(S,s0,max(tl/25,1.),seed=k,temp0=2.); k+=1; b=[list(map(int,z)) for z in b]; S.bind(); A=[]
        for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); A.append((X[z],V*Fn.ALLV[pose[z,h]],I["name"],lam))
        r=pool.map(whole,A,chunksize=1)
        if any(x is None for x in r): continue
        U=np.zeros((n,2))
        for z,x in zip(b,r): U[z]=x[0]
        q=J.State(X,b,U,I["name"],I["capacity"],[x[1] for x in r],[x[2] for x in r]); 
        if best is None or q.total()<best.total(): best=q
    s1=best.total(); J.run(best,tl-(time.time()-t0),np.random.default_rng(0),pool,temp=.3 if kind!="sensor" else .6,log=False); return best,s1,k
if __name__=="__main__":
    N=[os.path.basename(f)[:-5] for f in sorted(glob.glob(B+"instances/*.json"))]; N=[x for x in N if x.startswith("sensor")==(kind=="sensor")]; IN={x:json.load(open(B+"instances/%s.json"%x)) for x in N}
    for x in N: J._F[x]=ftof(IN[x])
    pick=sys.argv[2:]
    with SafePool(2) as pool:
        for x in N:
            if pick and not any(p in x for p in pick): continue
            I=IN[x]; n=len(I["targets"]); s1=None
            if "_n300_" in x:
                t,_,c,s=x.split("_"); fn="fin_%s_%s_%s_mix.pkl"%({"chakaria":"Chak","nijhum":"Nijh"}[t],c[1:],s)
                if not os.path.exists(fn): print("no plan yet",x,flush=True); continue
                r,U,T,Ac=pickle.load(open(fn,"rb")); q=J.State(np.array(I["targets"]),r,U,x,I["capacity"],T,Ac)
            else: q,s1,k=go(I,pool,{20:45,50:90,100:150,200:300}[n])
            s,c=pack(I,q,pool); fn=B+"solutions/%s.json"%x; old=json.load(open(fn))["score"] if os.path.exists(fn) else 1e9; print(x,"new %.1f"%s["score"],"old %.1f"%old,"saves %.2f%%"%(100*(1-s["score"]/old)),"errors",c["errors"][:2],flush=True)
            if not c["errors"] and s["score"]<old-1e-3: json.dump(s,open(fn,"w"))
