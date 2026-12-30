"""95 % confidence intervals for the method against the shortest routes and against the plain turn penalty over the 20 random fields (paired by field, wind of Chakaria; for the shortest routes also the mean of both winds).
Extra objective in per cent of the method, with and without the turnarounds.  t interval over the 20 fields, and a percentile bootstrap (20,000 samples of fields) as a check.   python confint.py  -> confint.json"""
import json,numpy as np
from scipy import stats
rd=lambda f:[json.loads(l) for l in open(f)]
N={(r["site"],r["cap"],r["seed"]):r["final"] for r in rd("main3.jsonl")}; O={(r["site"],r["cap"],r["seed"]):r["final"] for r in rd("main.jsonl")}; P={(r["site"],r["cap"],r["seed"]):r["final"] for r in rd("turn_mainF.jsonl")}
g=np.random.default_rng(1); W=g.integers(0,20,(20000,20)); out=[]
def ci(x): x=np.asarray(x); m=x.mean(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; b=np.percentile(x[W].mean(1),[2.5,97.5]); return dict(mean=m,t=[m-h,m+h],boot=list(b),wins=int((x>0).sum()))
for nm,D,S in (("shortest",O,("Chakaria",)),("shortest, both winds",O,("Chakaria","Nijhum Dwip")),("penalty",P,("Chakaria",))):
    for c in (30,100):
        for t in (0,1):
            T=t*180*-(-300//c); x=[np.mean([100*((D[s,c,k]-T)/(N[s,c,k]-T)-1) for s in S]) for k in range(20)]; r=dict(against=nm,cap=c,without_turnarounds=bool(t),**ci(x)); out.append(r); print(nm,c,"without turnarounds" if t else "objective","mean %.3f  t [%.3f, %.3f]  bootstrap [%.3f, %.3f]  better on %d of 20"%(r["mean"],*r["t"],*r["boot"],r["wins"]))
json.dump(out,open("confint.json","w"),indent=1,default=float)
