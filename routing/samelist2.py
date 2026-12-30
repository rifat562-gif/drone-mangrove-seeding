"""Gain on random fields, same routes: the final plans of the 80 main instances with the best of 36 listed velocities per target in place of the free ones (order kept, better direction)."""
import json,pickle,numpy as np,experiments as E,joint as J,fine as Fn,polish as P
from sj import Light,route_dp
M={(r["site"],r["cap"],r["seed"]):r for r in map(json.loads,open("main3.jsonl"))}; o=open("samelist3.jsonl","w")
for (site,cap,sd),m in sorted(M.items()):
    r,U,T,Ac=pickle.load(open("cr_main3_%s_%d_%d.pkl"%(site[0],cap,sd),"rb")); X=E.field(sd); S=Light(site,cap,X); ft=J._ft(site); p0=float(P.p_of(ft,(0.,0.))); cost=hits=0.
    for z in r:
        c,q,h=route_dp(X,list(z),S.off,S.add); cost+=c; v=5*Fn.ALLV[h]; hits+=sum(float(P.p_of(ft,(a,b))) for a,b in v)
    f=cost-S.lam*(p0*len(X)-hits); d=dict(site=site,cap=cap,seed=sd,objective=cost+180*len(r),flight=f,hits=hits,k=len(r),free=m["final"]); o.write(json.dumps(d)+"\n"); o.flush()
R=[json.loads(l) for l in open("samelist3.jsonl")]
for c in (30,100): v=[r for r in R if r["cap"]==c]; print(c,len(v),"free velocities cut the objective by %.2f%% (%.2f to %.2f)"%tuple(f([100*(1-r["free"]/r["objective"]) for r in v]) for f in (np.mean,min,max)))
