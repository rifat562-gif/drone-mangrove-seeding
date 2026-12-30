"""Fly the plans of runin.py (method, other run-ins) in PX4, same settings as the random fields, and log the tilt of the drone during the run-ins.
python fly_run.py out.jsonl 1,0.3 100,30          (PX4 must be running)"""
import sys,os,json,time,pickle,numpy as np
G=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,G+".."); os.chdir(G+"..")
import sitl_validate as V,experiments as E,seeding_sim as S
from sitl_fly import PARAMS,Sitl
sys.path.insert(0,G)
def build(so,run,dt=.02):
    """the planned flight at 50 Hz, the release times and the planned acceleration just before every run-in"""
    tk,pk,vk,ak,ev,ap=[0.],[np.zeros(2)],[np.zeros(2)],[],[],[]
    def seg(h,a): pk.append(pk[-1]+vk[-1]*h+.5*a*h*h); vk.append(vk[-1]+a*h); ak.append(a); tk.append(tk[-1]+h)
    for k,(T,A) in enumerate(zip(so["leg"],so["acc"])):
        for a in A: seg(T/len(A),a)
        if k<len(so["targets"]): ap.append(A[-1]); seg(run,np.zeros(2)); ev.append((tk[-1],tk[-1]))
    tk,pk,vk,ak=map(np.array,(tk,pk,vk,ak)); ts=np.arange(0,tk[-1],dt); j=np.clip(np.searchsorted(tk,ts,side="right")-1,0,len(ak)-1); u=(ts-tk[j])[:,None]
    return dict(t=ts,p=pk[j]+vk[j]*u+.5*ak[j]*u**2,v=vk[j]+ak[j]*u,a=ak[j],T=tk[-1],events=ev),np.array(ap)
def tilt(att,t0,events,U,run,wind,kdv=.3,g=9.81):
    """horizontal pull of the rotors (g tan of the tilt, east and north) minus the pull that holds the speed against the air, every 0.05 s from the start of the run-in to 0.1 s after the release"""
    A=np.array(att); t=A[:,0]-t0; r,p,y=A[:,1],A[:,2],A[:,3]; zx=np.cos(r)*np.sin(p)*np.cos(y)+np.sin(r)*np.sin(y); zy=np.cos(r)*np.sin(p)*np.sin(y)-np.sin(r)*np.cos(y); zz=np.cos(r)*np.cos(p); n=-g*zx/zz; e=-g*zy/zz; o=[]          # body z axis points down, north-east-down frame
    for (te,_),u in zip(events,U): s=te-run+np.arange(0,run+.101,.05); h=kdv*(np.asarray(u)-wind); o.append(np.c_[np.interp(s,t,e)-h[0],np.interp(s,t,n)-h[1]].round(3).tolist())
    return o
if __name__=="__main__":
    out=G+sys.argv[1]; done={tuple(json.loads(l)["key"]) for l in open(out)} if os.path.exists(out) else set(); sim=Sitl(); att=[]; rm=sim.m.recv_match
    def recv(*a,**k):
        m=rm(*a,**k)
        if m is not None and m.get_type()=="ATTITUDE": att.append((m.time_boot_ms/1000.,m.roll,m.pitch,m.yaw))
        return m
    sim.m.recv_match=recv
    for site in ("Chakaria","Nijhum Dwip"):
        u=E.SITES[site]; w=float(S.wind_at(5.0,u,E.base_cfg()["z0"])); sim.setup(dict(PARAMS,SIH_WIND_E=-w,SIH_WIND_N=0.0)); sim.interval(30,50); tab=V.OffsetTable(u,E.base_cfg())
        for run in map(float,sys.argv[2].split(",")):
            for sd in (0,1):
                for cap in map(int,sys.argv[3].split(",")):
                    v,b,U,T,Ac=pickle.load(open(G+"runin_%s_%d_%d_%g_method.pkl"%(site[0],sd,cap,run),"rb")); X=E.field(sd)
                    for k,z in enumerate(b):
                        key=(site,sd,cap,run,k)
                        if key in done: continue
                        so=dict(targets=X[z],U=U[z],leg=list(map(float,T[k])),acc=[np.array(a) for a in Ac[k]]); t0=time.time(); tr,ap=build(so,run); att.clear(); log=sim.fly_traj(tr); rel=V.releases_offboard(log,so,tr,tab); tl=tilt(att,log["t_start"],tr["events"],U[z],run,np.array([w,0.]))
                        open(out,"a").write(json.dumps(dict(key=key,traj_t=float(tr["T"]),speed=np.hypot(*U[z].T).round(2).tolist(),rel=rel,before=ap.round(3).tolist(),tilt=tl))+"\n"); d=[np.hypot(*x["miss_pred"]) for x in rel]; print(key,"traj %.0f miss %.3f p95 %.2f wall %.0f"%(tr["T"],np.median(d),np.percentile(d,95),time.time()-t0),flush=True)
