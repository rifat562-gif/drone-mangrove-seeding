"""Ten new random fields of 300 targets (wind of Chakaria) that played no part in the choice of the leg costs.  60 s each: method, same search with a plain turn penalty (price c0 of the seeds), shortest routes.
python holdout.py out.jsonl"""
import sys,os,json,time,cr,price,rti,experiments as E
from safepool import SafePool
SEEDS=range(500,510)
if __name__=="__main__":
    out=sys.argv[1]; done={(r["seed"],r["cap"],r["mode"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); F=price.table(cr.KAPPA["Chakaria"],cr.RUN); P=price.table(cr.KAPPA["Chakaria"],cr.RUN,eq8=price.plain(cr.KAPPA["Chakaria"]*.6,cr.RUN*.6))
    for sd in SEEDS:
        for cap in (30,100):
            for m in ("method","penalty","shortest"):
                if (sd,cap,m) in done: continue
                cr.TAB["Chakaria"]=P if m=="penalty" else F
                with SafePool(2) as pool: q,r=cr.plan(E.field(sd),"Chakaria",cap,60.,sd,pool) if m!="shortest" else rti.plan(E.field(sd),"Chakaria",cap,"restarts",60.,sd,pool)
                r=dict(seed=sd,cap=cap,**r); r["mode"]=m; open(out,"a").write(json.dumps(r,default=float)+"\n"); print({k:v for k,v in r.items() if k!="tries"},flush=True)
