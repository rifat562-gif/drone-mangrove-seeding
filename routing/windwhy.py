"""Review 3: why do hits stay below the replanned value after the common shift?  Remaining error of the shift for every release velocity of a plan: exact change of the offset minus the change for an object dropped at rest; and a better common vector (mean change over the velocities of the plan)."""
import json,pickle,numpy as np,seeding_sim as S,experiments as E
cfg=dict(E.base_cfg(),ball_density=E.PAY["density"]); M=E.PAY["mass"]; rng=np.random.default_rng(12)
def off(v,h,d,u,z): return S.fall_offsets(5.,v,h,d,u,z,mass=M,cfg=cfg)
for site,uf in E.SITES.items():
    for cap in (30,100):
        U=np.vstack([np.vstack([q["U"] for (k,_),q in pickle.load(open("rtip_%s_%d_%d.pkl"%(site[:4],cap,s),"rb")).items() if k=="pol"]) for s in range(4)]); v=np.hypot(*U.T); h=np.arctan2(U[:,1],U[:,0]); n=len(U); z2=np.zeros((n,2)); d0=np.zeros(n); o=np.zeros(n)
        for a in (0,30,90,180):
            t=np.radians(a); D=off(v,h,d0+t,uf,z2)-off(v,h,d0,uf,z2); r=off(o,o,d0+t,uf,z2)-off(o,o,d0,uf,z2); e=D-r; m=D.mean(0); V=np.repeat(U,25,0); N=len(V); vv=np.hypot(*V.T); hh=np.arctan2(V[:,1],V[:,0]); dd=np.zeros(N); sg=cfg["turb_intensity"]*S.wind_at(2.5,uf,cfg["z0"]); er=rng.normal(0,cfg["wind_est_std"],(N,2)); act=off(vv,hh,dd+t,uf,rng.normal(0,1,(N,2))*sg); fo=off(vv,hh,dd,uf,np.zeros((N,2))); oo=np.zeros(N); noise=rng.normal(0,cfg["pos_std"],(N,2))+rng.normal(0,cfg["release_jitter"],N)[:,None]*V; res=[]
            rest=off(oo,oo,dd+t,uf,er)-off(oo,oo,dd,uf,np.zeros((N,2))); meas=off(oo,oo,dd+t,uf,er)-off(oo,oo,dd+t,uf,np.zeros((N,2)))
            for sh in (rest,m+meas,np.repeat(D,25,0)+meas): x=act-fo-sh+noise; res.append(float((np.hypot(*x.T)<=cfg["hit_radius"]).mean()))
            print(site[:4],cap,a,"needed change %.2f m at rest %.2f"%(np.hypot(*D.T).mean(),np.hypot(*r[0])),"left over: mean vector %s spread %.2f, mean size %.2f m, max %.2f"%(e.mean(0).round(2),np.sqrt(e.var(0).sum()),np.hypot(*e.T).mean(),np.hypot(*e.T).max()),"hits rest-shift %.3f mean-shift %.3f exact %.3f"%tuple(res),flush=True)
