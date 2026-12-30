"""Lower bounds for the 12 small seeding fields of the test set (20, 50, 100 targets, tank of 10, weight 12.5 s) with the cutting planes of bounds6.py.   python small6.py -> smallb9.jsonl"""
import json,os,time,numpy as np,bounds6 as B
I="../testset/"; OUT="smallb9.jsonl"
if __name__=="__main__":
    done={r["name"] for r in map(json.loads,open(OUT))} if os.path.exists(OUT) else set()
    for f in sorted(os.listdir(I+"instances")):
        nm=f[:-5]
        if "_c10_" not in nm or nm in done: continue
        g=json.load(open(I+"instances/"+f)); X=np.array(g["targets"],float); Q=g["capacity"]; n=len(X); site="Chakaria" if nm.startswith("chak") else "Nijhum Dwip"; plan=json.load(open(I+"solutions/"+f))["score"]; assert Q==10 and abs(g["weight"]-12.5)<1e-9 and abs(g["run_in"]-.6)<1e-9; t=time.time()
        b=B.Bound(site,X,[12.5]); s=B.Box(b,0,Q,B.guess(X,plan-180*(n//Q),Q),False); m,c0=s.run(60,.3); s=B.Box(b,0,Q,m); m,v=s.run(60,.1); L,o=b.final(0,Q,m); np.save("ctab/mu6_%s_%d_obj.npy"%(nm,Q),m); r=dict(name=nm,n=n,bound=float(L),plan=plan,flights={k:float(x) for k,x in o.items()},its=len(s.h),sec=round(time.time()-t)); open(OUT,"a").write(json.dumps(r)+"\n"); print(r,flush=True)
