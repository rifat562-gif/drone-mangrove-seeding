import sys, json, numpy as np
sys.path.insert(0,'..'); import os; os.chdir('..')
import sitl_validate as V, experiments as E, seeding_sim as S
R=[json.loads(l) for l in open('routing/sitl_speed.jsonl')]; nz={}
def noise(site,v):
    if (site,v) not in nz:
        S.STRATEGIES['n']=dict(h=5.,cruise=5.,v_rel=v,comp=True,stop=v==0); nz[site,v]=V.noise_samples('n',E.SITES[site],E.base_cfg(),np.random.default_rng(0),20000)
    return nz[site,v]
need={100:3,30:10}; G={}
for r in R: G.setdefault(tuple(r['key'][:4]),[]).append(r)
res={}
for k,rs in G.items():
    if len(rs)!=need[k[2]]: continue
    n=0;h=0;hm=0;ms=[]
    for r in rs:
        for v,x in zip(r['speed'],r['rel']):
            z=noise(k[0],v); h+=np.mean(np.hypot(*(z+np.array(x['miss_pred'])).T)<=.5); hm+=np.mean(np.hypot(*z.T)<=.5); n+=1; ms.append(np.hypot(*x['miss_pred']))
    T=sum(r['traj_t'] for r in rs)+180*len(rs)
    res[k]=(3600*h/T,3600*hm/T,h/n,np.median(ms),T)
for k,v in res.items():
    s=res.get(k[:3]+('STOP',)); f=res.get(k[:3]+('FIX5',))
    print(k,'PX4/h %.1f model/h %.1f hit %.3f miss %.3f'%v[:4], '| vs STOP px4 %.3f model %.3f'%(v[0]/s[0],v[1]/s[1]) if s else '', '| vs FIX5 px4 %+.1f%% model %+.1f%%'%(100*(v[0]/f[0]-1),100*(v[1]/f[1]-1)) if f else '')
