"""The fields of rule2.py again, with a plain turn penalty (turntab.py) in place of the table.  python rule3.py out.jsonl fields d,.. kappa,.."""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,joint as J,turntab as T
from safepool import SafePool
from hg import hgs
from rule import lin,field,state
from rule2 import rs
if __name__=="__main__":
    out,F,DS,KS=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")],[float(x) for x in sys.argv[4].split(",")]; tl=40.; cap=100; done=T.done(out,"seed","d","kappa"); FT={k:lin(k) for k in KS}
    for k in KS: J._F["k%g"%k]=FT[k]
    TB={k:T.tab("lin%g"%k,1.) for k in KS}
    with SafePool(2) as pool:
        for sd in F:
            for d in DS:
                X=field(d,sd) if sd>=0 else 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float); B=None
                for k in KS:
                    if (sd,d,k) in done: continue
                    key="k%g"%k; ft=FT[k]; B=B or [[list(map(int,z)) for z in x[1]] for x in pool.map(hgs,[(X,cap,10.,s) for s in (1,2)],chunksize=1)]; val=lambda q: q.total()-180*len(q.r)
                    Z=pool.map(rs,[(X,B[i%2],TB[k],cap,tl,i+1) for i in range(2)],chunksize=1); A=[state(X,z[1],key,cap,pool,ft) for z in Z]; c=min([q for q in A if q is not None],key=val); T.out(out,dict(seed=sd,d=d,kappa=k,P=val(c),P_all=[round(val(q),1) for q in A if q is not None]))
