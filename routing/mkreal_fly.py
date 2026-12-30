"""Plans of one satellite layout for the PX4 flyer: flyreal.pkl.  python mkreal_fly.py chakaria_2_precision
corner = the method, method = shortest routes, lawn = rows"""
import sys,pickle,numpy as np,full as Fu
from real3 import load
nm=sys.argv[1]; Z,X,site=load(nm); o={}
for cap in (100,30):
    for m in ("corner","method","lawn"):
        r,U,T,Ac=pickle.load(open("real_%s_%d_%s.pkl"%(nm,cap,m),"rb")); lam=12.5 if cap==30 else 6.4; t_=0.
        for k,z in enumerate(r): ok,t,h,u,tt,ac,c=Fu.fin((X[z],U[z],T[k],Ac[k],site,lam)); assert ok,c; o[cap,m,k]=dict(targets=X[z],U=u,leg=list(map(float,tt)),acc=[np.array(a) for a in ac],model_t=float(t),model_hits=float(h)); t_+=t
        print(nm,cap,m,"flights",len(r),"flight time %.1f"%t_,flush=True)
pickle.dump((nm,site,o),open("flyreal.pkl","wb"))
