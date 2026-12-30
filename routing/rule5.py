"""When is the shortest order good enough?  Fields of 300 targets, uniform random (0, 1, 2) or on a square grid (-1), tank of 100, linear offset o(u) = kappa u, run-in delta, only flight time counts.
S = shortest routes with free velocities (best of two runs of 10 s, taken from rule2.jsonl and rule4.jsonl where they are there), F = the method: route search with the leg costs of price.py (two runs of 40 s from the same shortest routes).
python rule5.py out.jsonl fields d,.. kappa:delta,..          (kappa:delta = 0:0 are fixed points without a run-in)"""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,gen as Q,price
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn
from rule2 import rs
FT={}
def val(X,b,k,dl,pool):
    """flight time with free velocities"""
    ft=FT.setdefault(k,lin(k)); b,H=Q.start_light(X,[list(map(int,z)) for z in b],ft,0.,dl); t=Q.tune(X,b,H,"k%gd%g"%(k,dl),ft,0.,pool,dl); return None if t is None else (t[1],b,t[2])
best=lambda L: min([x for x in L if x is not None],key=lambda x:x[0])
if __name__=="__main__":
    out,F,DS,KD=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[tuple(eval(y) for y in x.split(":")) for x in sys.argv[4].split(",")]; cap=100
    key=lambda sd,d,k,dl: (sd,round(d,2),round(k,3),round(dl,3)); done={key(r["seed"],r["d"],r["kappa"],r["run"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); old={}
    for f,dl in (("rule2.jsonl",.6),("rule4.jsonl",0.)):
        if os.path.exists(f): old.update({key(r["seed"],r["d"],r["kappa"],dl):(r["S"],r["S_len"]) for r in map(json.loads,open(f))})
    for k,_ in KD: FT.setdefault(k,lin(k))
    with SafePool(2) as pool:
        for sd in F:
            for d in DS:
                X=field(d,sd) if sd>=0 else 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float); B=None
                for k,dl in KD:
                    q=key(sd,d,k,dl)
                    if q in done: continue
                    t0=time.time(); B=B or [[list(map(int,z)) for z in x[1]] for x in pool.map(hgs,[(X,cap,10.,s) for s in (1,2)],chunksize=1)]; r=dict(seed=sd,d=d,kappa=k,run=dl)
                    if q in old: r["S"],r["S_len"]=old[q]
                    else: v=best([val(X,b,k,dl,pool) for b in B]); r["S"],r["S_len"]=v[0],turn(X,v[1])
                    Z=pool.map(rs,[(X,B[i],price.table(k,dl),cap,40.,i+1) for i in range(2)],chunksize=1); A=[val(X,z[1],k,dl,pool) for z in Z]; v=best(A); r.update(F=v[0],F_len=turn(X,v[1]),F_all=[round(a[0],1) for a in A if a is not None],est=[round(z[0],1) for z in Z],sec=round(time.time()-t0))
                    open(out,"a").write(json.dumps(r)+"\n"); pickle.dump(v,open("rule5_%d_%g_%g_%g.pkl"%(sd,d,k,dl),"wb")); print({x:(round(y,2) if isinstance(y,float) else y) for x,y in r.items() if not x.endswith("_len")},"S longer than F by %.2f%%"%(100*(r["S"]/r["F"]-1)),flush=True)
