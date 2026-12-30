"""Would one more flight than necessary shorten the routes on the satellite layouts?  HGS-CVRP on distances with at most K and at most K+1 routes, K = ceil(N/Q), two runs of 10 s each, the shorter one counts.   python moreflights.py out.jsonl"""
import sys,os,json,numpy as np
from safepool import SafePool
from real3 import NAMES,load
def hgs(a):
    import hygese as H; X,cap,sec,seed,nv=a; Y=np.vstack([[0.,0.],X])*100; Y=Y-Y.min(0); D=np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)); n=len(X)
    r=H.Solver(parameters=H.AlgorithmParameters(timeLimit=sec,seed=seed),verbose=False).solve_cvrp(dict(distance_matrix=D,num_vehicles=nv,depot=0,demands=np.r_[0,np.ones(n)],vehicle_capacity=cap,service_times=np.zeros(n+1),x_coordinates=Y[:,0],y_coordinates=Y[:,1]),rounding=False); return r.cost/100,len([z for z in r.routes if len(z)])
if __name__=="__main__":
    out=sys.argv[1]; done={(r["name"],r["cap"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for nm in NAMES:
        _,X,_=load(nm); n=len(X)
        for cap in (30,100):
            if (nm,cap) in done: continue
            K=-(-n//cap)
            with SafePool(2) as pool: a,b=(min(pool.map(hgs,[(X,cap,10.,s,K+e) for s in (1,2)],chunksize=1)) for e in (0,1))
            r=dict(name=nm,n=n,cap=cap,K=K,length=a[0],routes=a[1],length_more=b[0],routes_more=b[1],shorter_m=a[0]-b[0],shorter_s=(a[0]-b[0])/5); open(out,"a").write(json.dumps(r)+"\n"); print(r,flush=True)
