"""Plain turn penalty with a price of its own for every spacing (the best one of that tuning grid in objtune2.jsonl), and with -0.05 V/A for the sensors with a tank of 100, on the test cases of objgrid.py.
Same starts, random numbers and time as in objgrid.py and objtune2.py.     python objspace.py s100|h10  -> objspace.jsonl"""
import sys,os,time; os.environ["LAMS"]="0,0"
import numpy as np,gen as Q,turntab as T
from cornerdata import LS
from safepool import SafePool
from hg import hgs
from rule import turn
from objgrid import OB,rs,val,best
from objtune2 import rd,put
if __name__=="__main__":
    ob=sys.argv[1]; h,cap=OB[ob]; sen=ob[0]=="s"; assert Q.V==(10. if sen else 5.) and Q.A==3.; ft=Q.ftof(h,5.2,dict(mass=.15,density=1200.))[:3]
    B1={r["sp"]:r["price"][int(np.argmin(r["mean"]))] for r in rd("objtune2.jsonl") if r["ob"]==ob}; O=[r for r in rd("objgrid.jsonl") if r["ob"]==ob]; D={(r["nx"],r["d"],r["price"]) for r in rd("objspace.jsonl") if r["ob"]==ob}
    for r in O:
        K={(o["price"]):o["P"] for o in rd("objpen2.jsonl") if (o["ob"],o["nx"],o["d"])==(ob,r["nx"],r["d"])}; K[r["price"]]=r["P"]
        for p in dict.fromkeys([B1[r["sp"]]]+([-.05] if ob=="s100" else [])):
            if (r["nx"],r["d"],p) in D: continue
            t0=time.time()
            if p in K: v=K[p]
            else:
                X=5.+r["d"]*np.array([(i,j) for i in range(r["nx"]) for j in range(r["ny"])],float)
                with SafePool(2) as pool:
                    B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in (1,2)],chunksize=1)]; Z=pool.map(rs,[(X,B[i],T.price(p),cap,40.,i+1) for i in range(2)],chunksize=1); v=best([val(X,z[1],ft,ob,pool) for z in Z])[0]
            F=min(r["F"],r["start"]); put("objspace.jsonl",dict(ob=ob,nx=r["nx"],ny=r["ny"],sp=r["sp"],d=r["d"],F=r["F"],start=r["start"],price=p,for_spacing=int(p==B1[r["sp"]]),P=v,again=int(p not in K),sec=round(time.time()-t0))); print("   %+.2f%%"%(100*(min(v,r["start"])/F-1)),flush=True)
