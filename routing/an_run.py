"""PX4 flights with other run-ins (fly_run.py) next to the flights with 0.6 s: share of hits, miss and gain over the stopping drone, and how fast the tilt of a turn fades during the run-in.  Reads sitl_run.jsonl and sitl_speed.jsonl, writes px4_run.json."""
import json,os,sys,numpy as np
G_='./' if not os.path.exists('an_rti.py') else os.path.abspath('.')+'/'
exec(open(G_+'an_rti.py').read().split("for cap in (30,100):")[0])
os.chdir(G_); Q={}
for l in open('sitl_run.jsonl'): r=json.loads(l); s,sd,cap,run,k=r['key']; Q.setdefault((s,sd,cap,run),{})[k]=r
def val(k,rs):
    H=[];Hm=[];ms=[]
    for r in rs:
        for v,x in zip(r['speed'],r['rel']): z=nz_near(k[0],v); H.append(np.mean(np.hypot(*(z+np.array(x['miss_pred'])).T)<=.5)); Hm.append(np.mean(np.hypot(*z.T)<=.5)); ms.append(np.hypot(*x['miss_pred']))
    T=sum(r['traj_t'] for r in rs)+180*len(rs); return 3600*sum(H)/T,3600*sum(Hm)/T,float(np.mean(H)),float(np.median(ms)),float(np.percentile(ms,95)),T-180*len(rs),float(np.mean(Hm))
out={}; F4=[(s,sd) for s in ('Chakaria','Nijhum Dwip') for sd in (0,1)]; RUNS=sorted({k[3] for k in Q}|{.6})
for cap in (30,100):
    for run in RUNS:
        V=[]
        for s,sd in F4:
            rs=G.get((s,sd,cap,'CR')) if run==.6 else list(Q.get((s,sd,cap,run),{}).values())
            if not rs or sum(len(r['rel']) for r in rs)!=300: continue
            a=val((s,),rs); b=res[s,sd,cap,'STOP']; V.append((a[0]/b[0],a[1]/b[1])+a[2:])
        if len(V)==4: m=np.mean(V,0); out['%d_%g'%(cap,run)]=dict(px4=float(m[0]),model=float(m[1]),hit=float(m[2]),miss=float(m[3]),miss95=float(m[4]),flight=float(m[5]),hit_model=float(m[6]),each=[round(v[0],3) for v in V]); print(cap,'run-in %.1f'%run,{k:(round(v,3) if not isinstance(v,list) else v) for k,v in out['%d_%g'%(cap,run)].items()})
A=[]; B=[]
for k,q in Q.items():
    if k[3]<1: continue
    for r in q.values():
        for t,b in zip(r['tilt'],r['before']): A.append(np.array(t)[:21]); B.append(b)
if A:
    A=np.array(A); B=np.array(B); n=np.hypot(*B.T); w=n>1.; d=np.hypot(A[w][:,:,0],A[w][:,:,1]); al=(A[w]*B[w][:,None]).sum(2)/n[w][:,None]          # al: part of the pull along the planned acceleration of the turn
    f=al.mean(0)/n[w].mean(); print('targets with a turn before the run-in',int(w.sum()),'of',len(w)); print('share of the pull that is left after 0, 0.1, .. s',np.round(f[::2],3)); print('mean size of the rest (m/s^2)',np.round(d.mean(0)[::2],2)); out['tilt']=dict(n=int(w.sum()),of=len(w),t=[round(.05*i,2) for i in range(len(f))],share=[float(x) for x in f],size=[float(x) for x in d.mean(0)],planned=float(n[w].mean()))
json.dump(out,open('px4_run.json','w'),indent=1)
