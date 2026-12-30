"""PX4 flights on one satellite layout: gain over the stopping drone in the flight model and in the simulator, share of hits and tracking miss.  Reads sitl_real.jsonl, writes px4_real.json."""
import json,os,sys,numpy as np
sys.path.insert(0,'..')
exec(open('an_sitl.py').read().split("res={}")[0])
os.chdir('routing'); near=lambda v: round(float(v)*2)/2
P=[json.loads(l) for l in open('sitl_real.jsonl')]; nm=P[0]['layout']; site={'c':'Chakaria','n':'Nijhum Dwip'}[nm[0]]
def share(rs):
    H=[];M=[];ms=[]
    for r in rs:
        for v,x in zip(r['speed'],r['rel']): z=noise(site,near(v)); H.append(np.mean(np.hypot(*(z+np.array(x['miss_pred'])).T)<=.5)); M.append(np.mean(np.hypot(*z.T)<=.5)); ms.append(np.hypot(*x['miss_pred']))
    return np.array(H),np.array(M),np.array(ms)
hs,hm,_=share([r for r in R if r['key'][3]=='STOP' and r['key'][0]==site]); hs,hm=hs.mean(),hm.mean()          # hovering drone: share of hits in the simulator and in the model
ST={(r['name'],r['cap']):r for r in map(json.loads,open('real3.jsonl')) if r['mode']=='stop'}; out=dict(layout=nm,stop_hit=float(hs),stop_hit_model=float(hm))
for cap in (30,100):
    s=ST[nm,cap]; Ts=s['flight']+180*s['k']
    for m in ('lawn','method','corner'):
        rs=[r for r in P if r['key'][0]==cap and r['key'][1]==m]
        if not rs: continue
        n=sum(len(r['rel']) for r in rs)
        if n!=s['n'] if 'n' in s else False: print('incomplete',cap,m,n); continue
        H,M,ms=share(rs); T=sum(r['traj_t'] for r in rs)+180*len(rs); q=dict(flights=len(rs),n=n,flight=T-180*len(rs),px4=float(H.sum()/T/(n*hs/Ts)),model=float(M.sum()/T/(n*hm/Ts)),hit=float(H.mean()),hit_model=float(M.mean()),miss=float(np.median(ms)),miss95=float(np.percentile(ms,95))); out['%s_%d'%(m,cap)]=q; print(cap,'%-7s'%m,{k:round(v,3) for k,v in q.items()})
json.dump(out,open('px4_real.json','w'),indent=1); print('stopping drone: share of hits %.3f in PX4, %.3f in the model'%(hs,hm))
