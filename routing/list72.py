"""Does a finer list repair the search over listed velocities?  24 directions x 5, 3, 2 m/s (72 options, 2 GB of leg times), one search of 60 s, then free velocities. Same fields and seeds as listcmp.py."""
import json,numpy as np,experiments as E,full as Fu,pg3_72 as pg,fine as Fn,joint as J,gc
from safepool import SafePool
from adaptive import COARSE
if __name__=="__main__":
    L72=np.sort(np.concatenate([COARSE,(COARSE//24)*24+(COARSE%24+1)%24])); assert len(set(L72.tolist()))==72
    with SafePool(2) as pool:
        for sd in range(5):
            for cap in (30,100):
                X=E.field(sd); lam=J.LAM[0] if cap<=30 else J.LAM[1]; ft=J._ft("Chakaria"); off,add,p0=Fn.seed_tables(E.SITES["Chakaria"],lam,ft); I=pg.Inst(X,*Fn.build(X,np.tile(L72,(300,1)),off,add),cap,900.,180.); s=min(pg.initial_solutions(I).values(),key=lambda q:q[0])[1]; o,b,_,_=pg.ils(I,s,60.,seed=sd,temp0=2.); I.bind(); Q=[]; b=[list(map(int,z)) for z in b]
                for z in b: h=np.zeros(len(z),np.int32); pg.lib.route_heads(np.asarray(z,np.int32),len(z),h); Q.append((X[z],5*Fn.ALLV[L72[h]],"Chakaria",lam))
                del I; gc.collect(); R=pool.map(Fu.tr,Q,chunksize=1); U=np.zeros((300,2))
                for z,x in zip(b,R): U[z]=x[1]
                q=J.State(X,b,U,"Chakaria",cap,[x[2] for x in R],[x[5] for x in R]); r=dict(cap=cap,seed=sd,listed=float(o),free=float(q.total())); open("list72.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
