"""Are the best known plans of the 20-target fields improvable?  Every split into two flights of ten and every order, exact for 60 listed velocities; then the 3,000 best splits are fine-tuned with free velocities."""
import json,glob,time,ctypes as ct,numpy as np,fine as Fn,polish as P,experiments as E,joint as J,full as Fu
from safepool import SafePool
f=np.ctypeslib.ndpointer(np.float32,flags="C"); u=np.ctypeslib.ndpointer(np.uint32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); L=ct.CDLL("./libsub20.so"); L.run.argtypes=[ct.c_int]*3+[f,f,f,f,u]; L.run.restype=ct.c_longlong; L.path.argtypes=[ct.c_uint32,f,f,I,I]
LV=np.array([sp*24+2*h for sp in range(5) for h in range(12)])
if __name__=="__main__":
    with SafePool(2) as pool:
        for fn in sorted(glob.glob("../testset/instances/*_n20_c10_*.json")):
            Z=json.load(open(fn)); s=json.load(open(fn.replace("instances","solutions")))["score"]; site="Chakaria" if "chakaria" in fn else "Nijhum Dwip"; X=np.array(Z["targets"],float); lam=Z["weight"]; t=time.time(); ft=J._ft(site); off,add,p0=Fn.seed_tables(E.SITES[site],lam,ft); pose=np.tile(LV,(20,1)); C,st,en=Fn.build(X,pose,off,add)
            best=np.zeros(616665,np.float32); lst=np.zeros(616665,np.uint32); M=L.run(20,10,60,C,st,en,best,lst); full=(1<<20)-1; T=[i for i in range(M) if bin(int(lst[i])).count("1")==10]; d={int(lst[i]):float(best[i]) for i in T}; q=sorted((v+d[full^S],S) for S,v in d.items() if S&1); r=dict(name=Z["name"],known=s,listed=q[0][0]+360,dp_sec=round(time.time()-t)); q=q[:3000]; F=sorted({z for _,S in q for z in (S,full^S)}); jobs=[]
            for S in F: a=np.zeros(10,np.int32); h=a.copy(); L.path(S,C,en,a,h); jobs.append((X[a],5*Fn.ALLV[LV[h]],site,lam))
            R=pool.map(Fu.tr,jobs,chunksize=8); tc={}
            for S,j,x in zip(F,jobs,R):
                if x[0]: v=(x[1]**2).sum(1); tc[S]=float(np.sum(x[2])+.6*10+lam*sum(p0-float(P.p_of(ft,w)) for w in x[1]))
            w=sorted((tc[S]+tc[full^S]+360,v+360,S) for v,S in q if S in tc and full^S in tc); r.update(tuned=w[0][0],tuned_rank=[v for v,_ in q].index(w[0][1]-360) if 0 else int(np.argmin([abs(v+360-w[0][1]) for v,_ in q])),flights=len(F),worst_listed=q[-1][0]+360,sec=round(time.time()-t)); open("exact20.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
