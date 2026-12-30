"""Better plans for the free test set: shortest routes + free velocities (restarts), then the joint stage; a plan is stored only if it passes the checker and beats the old one. bench3.py mangrove|sensor [names]"""
import sys
from bench2 import *
from hg import hgs
def go3(I,pool,tl):
    X=np.array(I["targets"]); n=len(X); lam=I["weight"]; off=np.array([K.offset(I,V*v) for v in Fn.ALLV]); p0=I["p_hit"][0]; add=np.array([.6+lam*(p0-K.p_hit(I,V*v)) for v in Fn.ALLV]); pose=np.tile(COARSE,(n,1)); S=pg.Inst(X,*Fn.build(X,pose,off,add,V,3.),I["capacity"],900.,180.,K=min(15,n-1)); S.bind(); t0=time.time(); best=None; k=0
    while time.time()-t0<tl*.6:
        for d,b in pool.map(hgs,[(X,I["capacity"],max(1.,n/30),k+j+1) for j in range(2)],chunksize=1):
            b=[min((list(z),list(z)[::-1]),key=S.route_cost) for z in b]; A=[]
            for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); A.append((X[z],V*Fn.ALLV[pose[z,h]],I["name"],lam))
            r=pool.map(whole,A,chunksize=1)
            if any(x is None for x in r): continue
            U=np.zeros((n,2))
            for z,x in zip(b,r): U[z]=x[0]
            q=J.State(X,b,U,I["name"],I["capacity"],[x[1] for x in r],[x[2] for x in r])
            if best is None or q.total()<best.total(): best=q
        k+=2
    s1=best.total(); J.run(best,tl-(time.time()-t0),np.random.default_rng(0),pool,temp=.3 if kind!="sensor" else .6,log=False); return best,s1,k
if __name__=="__main__":
    N=[os.path.basename(f)[:-5] for f in sorted(glob.glob(B+"instances/*.json"))]; N=[x for x in N if x.startswith("sensor")==(kind=="sensor")]; IN={x:json.load(open(B+"instances/%s.json"%x)) for x in N}
    for x in N: J._F[x]=ftof(IN[x])
    pick=sys.argv[2:]
    with SafePool(2) as pool:
        for x in N:
            if (pick and not any(p in x for p in pick)) or "_n300_" in x and not pick: continue
            I=IN[x]; n=len(I["targets"]); fn=B+"solutions/%s.json"%x; old=json.load(open(fn))["score"]; q,s1,k=go3(I,pool,{20:20,50:60,100:100,200:200,300:300}[n]); s,c=pack(I,q,pool); s["method"]="shortest routes (HGS-CVRP), free velocities for each, joint improvement of order, speeds and directions"; print(x,"routes only %.1f"%s1,"new %.2f"%s["score"],"old %.2f"%old,"saves %.2f%%"%(100*(1-s["score"]/old)),"errors",c["errors"][:2],k,flush=True)
            if not c["errors"] and s["score"]<old-1e-3: json.dump(s,open(fn,"w"))
