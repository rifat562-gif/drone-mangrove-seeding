"""Plan with a forecast wind, fly in another wind.
 blind : release points stay where the forecast put them.   slide : the wind is measured before take-off (error 0.5 m/s per axis) and ALL release points are moved by one common vector; order, speeds and directions stay.
 replan-perfect ("known"): release points computed again with the measured wind for every drop."""
import json,pickle,numpy as np,seeding_sim as S,experiments as E
cfg=dict(E.base_cfg(),ball_density=E.PAY["density"]); M=E.PAY["mass"]; rng=np.random.default_rng(11); out=[]
R80={(r["site"],r["cap"],r["seed"]):r for r in map(json.loads,open("run80.jsonl"))}; P80={(r["site"],r["cap"],r["seed"]):dict(pol=dict(f=r["flight"],k=r["k"])) for r in map(json.loads,open("main3.jsonl"))}
def drops(U,uf,ut,dth,mode,rep):
    b=np.zeros(len(U)); a_=np.zeros((len(U),2)); vv=np.hypot(*U.T); hh=np.arctan2(U[:,1],U[:,0]); MS=(S.fall_offsets(5.,vv,hh,b+dth,ut,a_,mass=M,cfg=cfg)-S.fall_offsets(5.,vv,hh,b,uf,a_,mass=M,cfg=cfg)).mean(0) if mode=="slide" else None
    """U release velocities (m,2); forecast wind uf along +x; true wind ut turned by dth"""
    V=np.repeat(U,rep,0); n=len(V); v=np.hypot(*V.T); h=np.arctan2(V[:,1],V[:,0]); d0=np.zeros(n); sg=cfg["turb_intensity"]*S.wind_at(2.5,ut,cfg["z0"]); z2=np.zeros((n,2))
    act=S.fall_offsets(5.,v,h,d0+dth,ut,rng.normal(0,1,(n,2))*sg,mass=M,cfg=cfg); er=rng.normal(0,cfg["wind_est_std"],(n,2)); fo=S.fall_offsets(5.,v,h,d0,uf,z2,mass=M,cfg=cfg)
    if mode=="blind": pr=fo
    elif mode=="slide": o=np.zeros(n); pr=fo+MS+S.fall_offsets(5.,o,o,d0+dth,ut,er,mass=M,cfg=cfg)-S.fall_offsets(5.,o,o,d0+dth,ut,z2,mass=M,cfg=cfg)
    elif mode=="rest": o=np.zeros(n); pr=fo+S.fall_offsets(5.,o,o,d0+dth,ut,er,mass=M,cfg=cfg)-S.fall_offsets(5.,o,o,d0,uf,z2,mass=M,cfg=cfg)
    else: pr=S.fall_offsets(5.,v,h,d0+dth,ut,er,mass=M,cfg=cfg)
    e=act-pr+rng.normal(0,cfg["pos_std"],(n,2))+rng.normal(0,cfg["release_jitter"],n)[:,None]*V; return float((np.hypot(*e.T)<=cfg["hit_radius"]).mean())
ST={}
for q in map(json.loads,open("stop_hgs.jsonl")): ST[q["cap"],q["seed"]]=min(ST.get((q["cap"],q["seed"]),9e9),q["f"])
cond=[(f,0) for f in (.5,.75,1.,1.25,1.5,2.)]+[(1.,a) for a in (15,30,60,90,180)]+[(1.5,45)]
for site,uf in E.SITES.items():
    for cap in (30,100):
        U=np.vstack([np.vstack([q["U"] for (k,_),q in pickle.load(open("crp_%s_%d_%d.pkl"%(site[:4],cap,s),"rb")).items() if k=="pol"]) for s in range(4)]); f=np.mean([P80[site,cap,s]["pol"]["f"]+180*P80[site,cap,s]["pol"]["k"] for s in range(4)]); g=np.mean([ST[cap,s]+180*(300//cap) for s in range(4)]); Z=np.zeros((400,2))
        for r,a in cond:
            z=dict(site=site,cap=cap,ratio=r,turn=a)
            for m in ("blind","slide","rest","known"): p=drops(U,uf,uf*r,np.radians(a),m,25); q=drops(Z,uf,uf*r,np.radians(a),m,75); z[m]=p; z[m+"_stop"]=q; z[m+"_gain"]=(300*p/f)/(300*q/g)
            out.append(z); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in z.items()},flush=True)
json.dump(out,open("windtest5.json","w"))
