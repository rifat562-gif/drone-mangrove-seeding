"""How much of the gap is there for the ORDER of our own plan?  The bound for that order alone (cells may still be left with another velocity than they were reached), three cell sizes."""
import json,glob,numpy as np,free3 as F,fine_cells as C
L1,L2=C.Level(0),C.Level(1); L1.load(); L2.load(); g=C.groups()
for fn in sorted(glob.glob("../testset/instances/*_n20_c10_*.json")):
    Z=json.load(open(fn)); so=json.load(open(fn.replace("instances","solutions"))); s=so["score"]; site="Chakaria" if "chakaria" in fn else "Nijhum Dwip"; X=np.array(Z["targets"],float); b0=F.Bound(site,X,Z["weight"]); b0.D=F.D; b0.add=F.adds(F.FT[site],Z["weight"]); p1=C.Prob(L1,site,X,Z["weight"],b0); r=dict(name=Z["name"],plan=s)
    for nm,p in (("merged",C.pool(p1,g)),("main",p1),("small",None)):
        if p is None: p=C.Prob(L2,site,X,Z["weight"],p1)
        tot=360.
        for fl in so["flights"]:
            q=list(fl["targets"]); v=p.st[q[0]].astype(float)
            for a,b in zip(q[:-1],q[1:]): u=int(np.flatnonzero(p.nbr[b]==a)[0]) if p.nbr.shape[0]==20 else 0; v=(v[:,None]+p.Cn[b,u]*1e-4).min(0)
            tot+=float((v+p.en[q[-1]]).min())
        r[nm]=tot
    open("slack20.jsonl","a").write(json.dumps(r)+"\n"); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()},'flight gap of the order',{k:round(100*(s-r[k])/(s-360),1) for k in ("merged","main","small")},flush=True)
