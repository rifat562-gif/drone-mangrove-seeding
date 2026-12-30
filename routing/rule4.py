"""The fields of rule2.py with points that are truly fixed: no offset and no run-in (kappa = delta = 0), so the vehicle only has to pass over every target.
S = shortest routes (best of two runs of 10 s), S50 = the same with 50 s per run, C = search with the table of corner costs, P = search with the turn penalty (two runs of 40 s from the routes of 10 s), all with free velocities.
python rule4.py out.jsonl fields d,.."""
import sys,os,json,time,pickle; os.environ.setdefault("LAMS","0,0")
import numpy as np,gen as Q,turntab as T,cornertab as C
from safepool import SafePool
from hg import hgs
from rule import lin,field,turn
from rule2 import rs
FT=lin(0.); RUN=0.; NM="k0d0"
def val(X,b,pool,cap=100):
    """flight time with free velocities"""
    b,H=Q.start_light(X,[list(map(int,z)) for z in b],FT,0.,RUN); t=Q.tune(X,b,H,NM,FT,0.,pool,RUN); return None if t is None else (t[1],b,t[2])
if __name__=="__main__":
    out,F,DS=sys.argv[1],[int(x) for x in sys.argv[2].split(",")],[float(x) for x in sys.argv[3].split(",")]; tl=40.; cap=100; done=T.done(out,"seed","d"); TB=dict(C=C.table(NM),P=T.tab(NM,1.))
    with SafePool(2) as pool:
        for sd in F:
            for d in DS:
                if (sd,d) in done: continue
                t0=time.time(); X=field(d,sd) if sd>=0 else 5.+d*np.array([(i,j) for i in range(20) for j in range(15)],float); r=dict(seed=sd,d=d,kappa=0.,run=0.); K={}; best=lambda L: min([x for x in L if x is not None],key=lambda x:x[0])
                H={t:[[list(map(int,z)) for z in x[1]] for x in pool.map(hgs,[(X,cap,t,s) for s in (1,2)],chunksize=1)] for t in (10.,50.)}
                K["S"]=best([val(X,b,pool) for b in H[10.]]); K["S50"]=best([val(X,b,pool) for b in H[50.]])
                for nm in ("C","P"): Z=pool.map(rs,[(X,H[10.][i%2],TB[nm],cap,tl,i+1) for i in range(2)],chunksize=1); K[nm]=best([val(X,z[1],pool) for z in Z])
                for nm,v in K.items(): r[nm]=v[0]; r[nm+"_len"]=turn(X,v[1])
                r["sec"]=round(time.time()-t0); T.out(out,r); pickle.dump(K,open("rule4_%d_%g.pkl"%(sd,d),"wb"))
