"""Test set: solve every flight of the stored plans again in both directions with free velocities and keep the better one.  A plan is stored only if it passes the checker and beats the old one.  flipbench.py mangrove|sensor"""
from bench2 import *
def cost(f,ft,lam): s=(f[0]**2).sum(1); return float(np.sum(f[1])+.6*len(s)+lam*(-ft[2][1]*s-ft[2][2]*s*s).sum()) if f is not None else 1e9
def both(a):
    X,key,lam=a; ft=J._F[key]; o=[]
    for d in (1,-1): Y=X[::d]; p=np.vstack([[0,0],Y,[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; r=whole((Y,t*.8*V,key,lam)); o.append((cost(r,ft,lam),r))
    return o
if __name__=="__main__":
    N=[os.path.basename(f)[:-5] for f in sorted(glob.glob(B+"instances/*.json"))]; N=[x for x in N if x.startswith("sensor")==(kind=="sensor")]; IN={x:json.load(open(B+"instances/%s.json"%x)) for x in N}
    for x in N: J._F[x]=ftof(IN[x])
    with SafePool(2) as pool:
        for x in N:
            I=IN[x]; X=np.array(I["targets"],float); fn=B+"solutions/%s.json"%x; s0=json.load(open(fn)); lam=I["weight"]; r=[list(map(int,f["targets"])) for f in s0["flights"]]; Z=pool.map(both,[(X[z],x,lam) for z in r],chunksize=1); U=np.zeros((len(X),2)); R=[];T=[];Ac=[]; n=0
            for z,o in zip(r,Z): b=o[1][0]<o[0][0]-1e-3; n+=b; q=o[int(b)][1]; w=z[::-1] if b else z; U[w]=q[0]; R.append(w); T.append(q[1]); Ac.append(q[2])
            q=J.State(X,R,U,x,I["capacity"],T,Ac); s,c=pack(I,q,pool); s["method"]=s0["method"] if n==0 else s0["method"].split(", both directions")[0]+", both directions tried for every flight"; print(x,"turned",n,"of",len(r),"new %.3f"%s["score"],"old %.3f"%s0["score"],"saves %.3f%%"%(100*(1-s["score"]/s0["score"])),"errors",c["errors"][:2],flush=True)
            if not c["errors"] and s["score"]<s0["score"]-1e-3: json.dump(s,open(fn,"w"))
