import json,numpy as np,os,sys
sys.path.insert(0,'..')
exec(open('an_sitl.py').read().split("res={}")[0])
os.chdir('routing'); res={}
def nz_near(site,v): return noise(site,round(float(v)*2)/2)
for k,rs in G.items():
    if len(rs)!=need[k[2]]: continue
    H=[];Hm=[];ms=[]
    for r in rs:
        for v,x in zip(r['speed'],r['rel']):
            z=nz_near(k[0],v); H.append(np.mean(np.hypot(*(z+np.array(x['miss_pred'])).T)<=.5)); Hm.append(np.mean(np.hypot(*z.T)<=.5)); ms.append(np.hypot(*x['miss_pred']))
    T=sum(r['traj_t'] for r in rs)+180*len(rs); res[k]=(3600*sum(H)/T,3600*sum(Hm)/T,np.mean(H),np.median(ms))
ST={}
for l in open('stop_hgs.jsonl'):
    q=json.loads(l); ST[q['cap'],q['seed']]=min(ST.get((q['cap'],q['seed']),9e9),q['f'])
for k in list(res):
    if k[3]=='STOP':        # the stopping drone gets the time of its best routes (HGS-CVRP); its share of hits does not depend on the order
        rs=G[k]; T=sum(r['traj_t'] for r in rs)+180*len(rs); Tn=ST[k[2],k[1]]+180*(300//k[2]); print('stop time flown %.0f, best plan %.0f (%.2f%%)'%(T,Tn,100*(T/Tn-1))); a=res[k]; res[k]=(a[0]*T/Tn,a[1]*T/Tn,a[2],a[3])
for cap in (30,100):
    for m in ('FIX5','VAR06','POL','NEW','RTI','CR'):
        q=[];qm=[];hit=[];mi=[]; OUT=globals().setdefault('OUT',{})
        for s in ('Chakaria','Nijhum Dwip'):
            for sd in (0,1):
                a,b=res.get((s,sd,cap,m)),res.get((s,sd,cap,'STOP'))
                if a and b: q.append(a[0]/b[0]); qm.append(a[1]/b[1]); hit.append(a[2]); mi.append(a[3])
        OUT['%s_%d'%(m,cap)]=dict(px4=float(np.mean(q)),model=float(np.mean(qm)),hit=float(np.mean(hit)),miss=float(np.mean(mi)),fields=len(q))
        print(cap,m,'fields',len(q),'PX4 vs stop',np.round(q,3),'mean %.3f'%np.mean(q),'| model mean %.3f'%np.mean(qm),'hit %.3f miss %.3f'%(np.mean(hit),np.mean(mi)))
print('stop hit',np.mean([v[2] for k,v in res.items() if k[3]=='STOP']),'drops flown',sum(len(r['rel']) for r in R))

OUT['stop_hit']=float(np.mean([v[2] for k,v in res.items() if k[3]=='STOP'])); json.dump(OUT,open('px4_summary.json','w'),indent=1)
