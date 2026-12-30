"""Test set: routes of the corner search (main runs, small fields, sensors) with free velocities, both directions tried for every flight.  A plan is stored only if it passes the checker and beats the stored one.
python put_cr.py mangrove|sensor"""
from flipbench import *
if __name__=="__main__":
    N=[os.path.basename(f)[:-5] for f in sorted(glob.glob(B+"instances/*.json"))]; N=[x for x in N if x.startswith("sensor")==(kind=="sensor") and not x.startswith("real")]; IN={x:json.load(open(B+"instances/%s.json"%x)) for x in N}
    for x in N: J._F[x]=ftof(IN[x])
    with SafePool(2) as pool:
        for x in N:
            I=IN[x]; X=np.array(I["targets"],float); fn=B+"solutions/%s.json"%x; old=json.load(open(fn))["score"]; lam=I["weight"]
            if "_n300_" in x: t,_,c,s_=x.split("_"); f="cr_main3_%s_%s_%s.pkl"%({"chakaria":"C","nijhum":"N"}[t],c[1:],s_)
            else: f="crinst_%s.pkl"%x
            r=[list(map(int,z)) for z in pickle.load(open(f,"rb"))[0]]; Z=pool.map(both,[(X[z],x,lam) for z in r],chunksize=1); U=np.zeros((len(X),2)); R=[];T=[];Ac=[]
            for z,o in zip(r,Z): b=o[1][0]<o[0][0]-1e-3; q=o[int(b)][1]; w=z[::-1] if b else z; U[w]=q[0]; R.append(w); T.append(q[1]); Ac.append(q[2])
            q=J.State(X,R,U,x,I["capacity"],T,Ac); s,c=pack(I,q,pool); s["method"]="corner search, free velocities, both directions tried for every flight"; print(x,"new %.3f"%s["score"],"old %.3f"%old,"saves %.3f%%"%(100*(1-s["score"]/old)),"errors",c["errors"][:2],flush=True)
            if not c["errors"] and s["score"]<old-1e-3: json.dump(s,open(fn,"w"))
