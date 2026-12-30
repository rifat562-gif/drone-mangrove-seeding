"""plans of the method (corner search) for the PX4 flyer and the wind test: crp_<site>_<cap>_<seed>.pkl"""
import pickle,numpy as np,full as Fu,experiments as E
for s in ("Chakaria","Nijhum Dwip"):
    for cap in (30,100):
        for sd in range(4):
            r,U,T,Ac=pickle.load(open("cr_main3_%s_%d_%d.pkl"%(s[0],cap,sd),"rb")); X=E.field(sd); o={}; lam=12.5 if cap==30 else 6.4
            for k,z in enumerate(r): ok,t,h,u,tt,ac,c=Fu.fin((X[z],U[z],T[k],Ac[k],s,lam)); assert ok,c; o["pol",k]=dict(targets=X[z],U=u,leg=list(map(float,tt)),acc=[np.array(a) for a in ac],model_t=float(t))
            pickle.dump(o,open("crp_%s_%d_%d.pkl"%(s[:4],cap,sd),"wb")); print(s,cap,sd,sum(x["model_t"] for x in o.values()),flush=True)
