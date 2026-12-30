"""Fly the plans of one satellite layout in PX4 (same settings as the random fields), directly from their planned accelerations.  python fly_real.py out.jsonl   (PX4 must be running)"""
import sys,os,json,time,pickle,numpy as np
G=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,G+".."); os.chdir(G+"..")
import sitl_validate as V,experiments as E,seeding_sim as S
from sitl_fly import PARAMS,Sitl
def build(so,dt=.02,run=.6):
    tk,pk,vk,ak,ev=[0.],[np.zeros(2)],[np.zeros(2)],[],[]
    def seg(h,a): pk.append(pk[-1]+vk[-1]*h+.5*a*h*h); vk.append(vk[-1]+a*h); ak.append(a); tk.append(tk[-1]+h)
    for k,(T,A) in enumerate(zip(so["leg"],so["acc"])):
        for a in A: seg(T/len(A),a)
        if k<len(so["targets"]): seg(run,np.zeros(2)); ev.append((tk[-1],tk[-1]))
    tk,pk,vk,ak=map(np.array,(tk,pk,vk,ak)); ts=np.arange(0,tk[-1],dt); j=np.clip(np.searchsorted(tk,ts,side="right")-1,0,len(ak)-1); u=(ts-tk[j])[:,None]
    return dict(t=ts,p=pk[j]+vk[j]*u+.5*ak[j]*u**2,v=vk[j]+ak[j]*u,a=ak[j],T=tk[-1],events=ev)
if __name__=="__main__":
    out=G+sys.argv[1]; done={tuple(json.loads(l)["key"]) for l in open(out)} if os.path.exists(out) else set(); nm,site,P=pickle.load(open(G+"flyreal.pkl","rb")); sim=Sitl(); u=E.SITES[site]; sim.setup(dict(PARAMS,SIH_WIND_E=-float(S.wind_at(5.0,u,E.base_cfg()["z0"])),SIH_WIND_N=0.0)); tab=V.OffsetTable(u,E.base_cfg())
    for (cap,m,k),so in P.items():
        if (cap,m,k) in done: continue
        t0=time.time(); tr=build(so); log=sim.fly_traj(tr); rel=V.releases_offboard(log,so,tr,tab)
        open(out,"a").write(json.dumps(dict(key=(cap,m,k),layout=nm,model_t=so["model_t"],model_hits=so["model_hits"],traj_t=float(tr["T"]),speed=np.hypot(*np.array(so["U"]).T).round(2).tolist(),rel=rel))+"\n")
        d=[np.hypot(*x["miss_pred"]) for x in rel]; print(cap,m,k,"traj %.0f miss %.3f p95 %.2f wall %.0f"%(tr["T"],np.median(d),np.percentile(d,95),time.time()-t0),flush=True)
