"""Independent test of the rule of Section 5.3 (the order can be taken from distances if kappa V >= 0.6 V^2/A, or if the targets are at least 3 turning radii apart) on new random fields, for tanks of 30 and 100.
20 cases drawn at random before the first run (generator 20261230): ten with kappa A/V from 0.6 to 1.2 and a spacing of 0.4 to 3 turning radii (uniform on a log scale), ten with a spacing of 3 to 5 turning radii and kappa A/V from 0 to 0.6, of which three are fixed points without a run-in.  Run-in from 0 to 0.6 s.  300 targets, fields 10 to 29 of rule.field, only flight time.
S = shortest routes (ten runs of 10 s), F = the method (two runs of 40 s from the first two, price.py), all with free velocities.   python ruletest.py out.jsonl"""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,price,rule5 as R
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn
from rule2 import rs
def cases():
    g=np.random.default_rng(20261230); L=[]
    for i in range(20):
        if i<10: a,s=g.uniform(.6,1.2),float(np.exp(g.uniform(np.log(.4),np.log(3.))))
        else: a,s=g.uniform(0,.6),g.uniform(3,5)
        dl=g.uniform(0,.6)
        if i>=17: a=dl=0.
        L.append((10+i,"slope" if i<10 else "wide",round(s*25/3,2),round(a*5/3,4),round(dl,3)))
    return L
if __name__=="__main__":
    out=sys.argv[1]; done={(r["seed"],r["cap"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for sd,part,d,k,dl in cases():
        for cap in (100,30):
            if (sd,cap) in done: continue
            R.FT.setdefault(k,lin(k))
            with SafePool(2) as pool:
                t0=time.time(); X=field(d,sd); B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X,cap,10.,s) for s in range(1,11)],chunksize=1)]; A=[R.val(X,b,k,dl,pool) for b in B]; v=R.best(A); r=dict(seed=sd,part=part,d=d,cap=cap,kappa=k,run=dl,agility=k*.6,S=v[0],S_len=turn(X,v[1]),start=R.best(A[:2])[0]); ts=time.time()-t0; P=dict(S=v)
                Z=pool.map(rs,[(X,B[i]+[[] for _ in range(-(-300//cap)-len(B[i]))],price.table(k,dl),cap,40.,i+1) for i in range(2)],chunksize=1); A=[R.val(X,z[1],k,dl,pool) for z in Z]; v=R.best(A); P["F"]=v; r.update(F=v[0],F_len=turn(X,v[1]),F_all=[round(a[0],1) for a in A if a is not None],sec=[round(ts),round(time.time()-t0-ts)])
                open(out,"a").write(json.dumps(r,default=float)+"\n"); pickle.dump(P,open("ruletest_%d_%d.pkl"%(sd,cap),"wb")); print({x:(round(y,2) if isinstance(y,float) else y) for x,y in r.items() if not x.endswith("_len")},"shortest behind the method by %+.2f%%"%(100*(r["S"]/min(r["F"],r["start"])-1)),flush=True)
