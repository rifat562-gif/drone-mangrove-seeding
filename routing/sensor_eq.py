"""The six sensor fields with the same computing time for every planner (40 s on two cores, as for the method in crinst2.jsonl):
shortest routes, best of several tries, and the search over listed velocities, two runs, all with free velocities at the end.   VV=10 AA=3 python sensor_eq.py out.jsonl"""
import sys,os,json,time,numpy as np,gen as Q,pg3 as pg
from cornerdata import poly
from safepool import SafePool
from hg import hgs
B="../testset/instances/"; SEC=40.
def listed(a):
    X,cap,ft,lam,sec,seed=a; t=time.time(); I=Q.inst(X,ft,lam,cap); s=min(pg.initial_solutions(I).values(),key=lambda z:z[0])[1]; o,b,_,_=pg.ils(I,s,max(1.,sec-(time.time()-t)),seed=seed,temp0=2.); b=[list(map(int,z)) for z in b]; del I; import gc; gc.collect(); return float(o),b
def free(X,b,ft,lam,nm,pool):
    b,H=Q.start_light(X,b,ft,lam); z=Q.tune(X,b,H,nm,ft,lam,pool); return None if z is None else (z[0]+180*len(b),z[1],len(b))
if __name__=="__main__":
    assert Q.V==10. and Q.A==3.; out=sys.argv[1]; done={(r["name"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    with SafePool(2) as pool:
        for sd in range(6):
            nm="sensor_n200_c25_%d"%sd; I=json.load(open(B+nm+".json")); X=np.array(I["targets"],float); ft=poly(I); lam,cap=I["weight"],I["capacity"]; assert lam==0
            for m in ("shortest","listed"):
                if (nm,m) in done: continue
                t=time.time(); A=[]
                if m=="shortest":
                    k=0
                    while True:
                        for d,b in pool.map(hgs,[(X,cap,10.,1000*sd+k+i+1) for i in range(2)],chunksize=1): A.append(free(X,[list(map(int,z)) for z in b],ft,lam,nm,pool))
                        k+=2; el=time.time()-t
                        if el+el/(k/2)*.5>SEC: break
                else:
                    for o,b in pool.map(listed,[(X,cap,ft,lam,SEC-5.,i+1) for i in range(2)],chunksize=1): A.append(free(X,b,ft,lam,nm,pool))
                A=[a for a in A if a]; v=min(A); r=dict(name=nm,mode=m,score=v[0],flight=v[1],k=v[2],all=[round(a[1],2) for a in A],sec=round(time.time()-t,1)); open(out,"a").write(json.dumps(r)+"\n"); print(r,flush=True)
