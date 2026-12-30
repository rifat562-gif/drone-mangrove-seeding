"""Test set: the ten satellite layouts with both tanks as instance files, with the best plan of the corner search, both directions tried for every flight, checked.  A stored plan is replaced only by a better one.  python put_real.py mangrove"""
from flipbench import *
import real3
NAME=lambda nm,c: "real_%s%s_%s_c%d"%({"chakaria":"c","nijhum_dwip":"n"}[nm.rsplit("_",2)[0]],nm.rsplit("_",2)[1],{"grid":"all","precision":"best"}[nm.rsplit("_",1)[1]],c)
if __name__=="__main__":
    rd=lambda f,m:{(r["name"],r["cap"]):(r["final"],m) for r in map(json.loads,open(f))}; C_=[rd("real5.jsonl","corner")]; best={k:min(D[k] for D in C_ if k in D) for k in C_[0]}; print(best)
    for nm in real3.NAMES:
        Z,X,site=real3.load(nm)
        for c in (30,100):
            T=json.load(open(B+"instances/%s_n300_c%d_0.json"%({"Chakaria":"chakaria","Nijhum Dwip":"nijhum"}[site],c))); x=NAME(nm,c)
            I=dict(T,name=x,about="Layout from satellite images, %s, block %s, %s on a 3 m grid (Sentinel-2; nobody has planted it): %d seeds, tank %d, drop from 5 m. The field is turned so that the wind (to the north-east) blows along x."%(site,nm.rsplit("_",2)[1],"all suitable spots" if nm.endswith("grid") else "only the best spots",len(X),c),targets=np.round(X,4).tolist()); json.dump(I,open(B+"instances/%s.json"%x,"w"))
            fn=B+"solutions/%s.json"%x
            old=json.load(open(fn))["score"] if os.path.exists(fn) else 9e9; f_,m_=best[nm,c]
            if old<9e9 and f_>old+2: print(x,"kept: stored %.2f, best run %.2f"%(old,f_),m_); continue
            J._F[x]=ftof(I); X=np.array(I["targets"]); lam=I["weight"]
            with SafePool(2) as pool:
                r,U0,T0,A0=pickle.load(open("real_%s_%d_%s.pkl"%(nm,c,m_),"rb")); r=[list(map(int,z)) for z in r]; Q_=pool.map(both,[(X[z],x,lam) for z in r],chunksize=1); U=np.zeros((len(X),2)); R=[];T=[];Ac=[]
                for z,o in zip(r,Q_): b=o[1][0]<o[0][0]-1e-3; q=o[int(b)][1]; w=z[::-1] if b else z; U[w]=q[0]; R.append(w); T.append(q[1]); Ac.append(q[2])
                q=J.State(X,R,U,x,c,T,Ac); s,ch=pack(I,q,pool)
                for rev,f in ((1,.8),(1,.5),(0,.5)):          # a flight that misses the 1 mm of the checker is solved again, first in the other direction
                    F_=sorted({int(e.split()[1].rstrip(":")) for e in ch["errors"]})
                    if not F_: break
                    for k in F_:
                        w=R[k][::-1] if rev else R[k]; Y=X[w]; p=np.vstack([[0,0],Y,[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; o=pool.map(whole,[(Y,t*f*V,x,lam)],chunksize=1)[0]
                        if o is not None: R[k]=w; U[w]=o[0]; T[k]=o[1]; Ac[k]=o[2]
                    q=J.State(X,R,U,x,c,T,Ac); s,ch=pack(I,q,pool); print("   solved again: flights",F_,"score %.3f"%s["score"],"errors",ch["errors"][:2],flush=True)
            s["method"]="corner search, free velocities, both directions tried for every flight"; print(x,len(X),"score %.3f"%s["score"],"stored %.3f"%old,m_,"errors",ch["errors"][:2],flush=True)
            if not ch["errors"] and s["score"]<old: json.dump(s,open(fn,"w"))
