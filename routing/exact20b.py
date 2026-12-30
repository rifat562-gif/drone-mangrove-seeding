"""Are the best known plans of the 20-target fields improvable?  Every split into two flights of ten and every order is priced exactly for 60 listed velocities. For the 3,000 best splits the best order of each half is solved with free velocities in both directions; the six best pairs also get a short joint search. A plan is stored if it passes the checker and beats the known one."""
import sys; sys.argv=["bench2.py","mangrove"]
from bench2 import *
import ctypes as ct, exact20 as X2
if __name__=="__main__":
    N=[os.path.basename(f)[:-5] for f in sorted(glob.glob(B+"instances/*_n20_c10_*.json"))]; IN={x:json.load(open(B+"instances/%s.json"%x)) for x in N}
    for x in N: J._F[x]=ftof(IN[x])
    with SafePool(2) as pool:
        for x in N:
            t=time.time(); I=IN[x]; X=np.array(I["targets"],float); lam=I["weight"]; off=np.array([K.offset(I,V*v) for v in Fn.ALLV]); p0=I["p_hit"][0]; add=np.array([.6+lam*(p0-K.p_hit(I,V*v)) for v in Fn.ALLV]); C,st,en=Fn.build(X,np.tile(X2.LV,(20,1)),off,add,V,3.)
            best=np.zeros(616665,np.float32); lst=np.zeros(616665,np.uint32); M=X2.L.run(20,10,60,C,st,en,best,lst); full=(1<<20)-1; d={int(lst[i]):float(best[i]) for i in range(M) if bin(int(lst[i])).count("1")==10}; q=sorted((v+d[full^S],S) for S,v in d.items() if S&1); r=dict(name=x,known=json.load(open(B+"solutions/%s.json"%x))["score"],listed=q[0][0]+360); q=q[:3000]; F=sorted({z for _,S in q for z in (S,full^S)}); A=[]; O=[]
            for S in F:
                a=np.zeros(10,np.int32); h=a.copy(); X2.L.path(S,C,en,a,h); u=V*Fn.ALLV[X2.LV[h]]; O+=[[int(z) for z in a],[int(z) for z in a[::-1]]]; A+=[(X[a],u,x,lam),(X[a[::-1]],-u[::-1],x,lam)]
            R=pool.map(whole,A,chunksize=8); val=lambda r: float(np.sum(r[1])+.6*10+lam*sum(p0-K.p_hit(I,w) for w in r[0])) if r else 1e9; T={S:min((val(R[2*k+j]),j,O[2*k+j],R[2*k+j]) for j in (0,1)) if False else min(((val(R[2*k+j]),j) for j in (0,1))) for k,S in enumerate(F)}; ix={S:k for k,S in enumerate(F)}; turned=sum(T[S][1] for S in F)
            w=sorted((T[S][0]+T[full^S][0]+360,k,S) for k,(_,S) in enumerate(q))[:6]; res=[]
            for v,k,S in w:
                two=[(O[2*ix[Z]+T[Z][1]],R[2*ix[Z]+T[Z][1]]) for Z in (S,full^S)]; U=np.zeros((20,2))
                for o,z in two: U[o]=z[0]
                s=J.State(X,[o for o,_ in two],U,x,10,[z[1] for _,z in two],[z[2] for _,z in two]); J.run(s,12.,np.random.default_rng(0),pool,temp=.2,log=False); sol,c=pack(I,s,pool); res.append((sol["score"],len(c["errors"]),sol))
            ok=[z for z in res if z[1]==0]; b=min(ok,key=lambda z:z[0]); r.update(tuned=w[0][0],tuned_rank=w[0][1],flights=2*len(F),turned=turned,joint=b[0],sec=round(time.time()-t)); open("exact20b.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
            if b[0]<r["known"]-1e-3: b[2]["method"]="near-exhaustive search over splits and orders, free velocities, both directions, short joint search"; json.dump(b[2],open(B+"solutions/%s.json"%x,"w")); print("  stored")
