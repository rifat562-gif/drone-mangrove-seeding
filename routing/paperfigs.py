import os, sys, json, pickle, collections
def apply_figure_style(sizes=(9,8,7)):
    a,b,c=sizes; plt.rcParams.update({'font.size':a,'axes.titlesize':a,'axes.labelsize':a,'legend.fontsize':b,'xtick.labelsize':c,'ytick.labelsize':c,'legend.frameon':False,
        'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42,'ps.fonttype':42})
def panel_letter(ax,letter,dx=-0.18,dy=1.02,**k): ax.text(dx,dy,letter,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom',ha='left')
def check_figure(*a,**k): pass
G='./'; OUT='./figures/'; os.makedirs(OUT,exist_ok=True); sys.path[:0]=['..','.']
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import joint as J, polish as P, experiments as E, wnlp as W
B,O,K,GR,G2='#1f5fa8','#d9730d','#222222','#8a8a8a','#6a4c9c'
rd=lambda f:[json.loads(l) for l in open(f)]
def path(T,Ac,n):
    p=np.zeros(2);v=np.zeros(2);X=[p];V=[v]
    for k in range(len(T)):
        h=T[k]/len(Ac[k])
        for a in Ac[k]:
            for _ in range(4): p=p+v*h/4+.5*a*(h/4)**2; v=v+a*h/4; X.append(p);V.append(v)
        if k<n:
            for _ in range(4): p=p+v*.15; X.append(p); V.append(v)
    return np.array(X),np.array(V)
def save(f,n,w=5.4):
    f.savefig(OUT+n); check_figure(f,OUT+n,final_width_in=w,min_pt=7,pictures=False)
which=sys.argv[1:]
apply_figure_style(sizes=(9,8,7))
if '1' in which:
    f,(a,b)=plt.subplots(1,2,figsize=(5.4,2.75),layout='constrained',gridspec_kw=dict(width_ratios=[1,1.25]))
    ft=J._ft('Chakaria'); off=lambda s,t:np.array([float(z) for z in P.off_of(ft,(s*np.cos(t),s*np.sin(t)))])
    th=np.linspace(0,2*np.pi,121); cm=plt.cm.viridis_r
    for s in (1,2,3,4,5): R=np.array([-off(s,t) for t in th]); a.plot(*R.T,color=cm(s/5.6+.08),lw=1.3); q=R[30]; a.annotate(f'{s} m/s' if s==5 else str(s),q,ha='center',va='center',fontsize=7,bbox=dict(fc='white',ec='none',pad=.8),zorder=4)
    for t in (np.radians(150),):
        r=-off(5,t); a.plot(*r,'o',ms=4.5,color=O,zorder=5); a.annotate('',xy=(0,0),xytext=r,arrowprops=dict(arrowstyle='->',color=O,lw=1.2,ls='--',shrinkA=3,shrinkB=5)); u=5*.36*np.array([np.cos(t),np.sin(t)]); a.annotate('',xy=r,xytext=r-1.5*u,arrowprops=dict(arrowstyle='-|>',color=K,lw=1.3,shrinkB=2))
        a.annotate('release\npoint',r,xytext=(7,3),textcoords='offset points',fontsize=7,va='bottom')
    a.plot(0,0,'*',ms=10,color=K,zorder=6); a.annotate('target',(0,0),xytext=(-6.6,5.9),ha='left',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6,color=K,shrinkB=5))
    a.set_aspect('equal'); a.set(xlabel='East of target, downwind (m)',ylabel='North of target (m)',xlim=(-7,8.5),ylim=(-7,6.6)); a.set_xticks([-6,-3,0,3,6]); a.set_yticks([-6,-3,0,3,6])
    r,U,T,Ac=pickle.load(open('cr_main3_C_30_0.pkl','rb')); X=E.field(0); 
    k=int(os.environ.get('FLIGHT','1')); z=r[k]; x,v=path(T[k],Ac[k],len(z)); s=np.hypot(*v.T); Rl=X[z]-np.array([[float(q) for q in P.off_of(ft,u)] for u in U[z]])
    lc=LineCollection(np.stack([x[:-1],x[1:]],1),cmap='viridis_r',lw=1.6,array=(s[1:]+s[:-1])/2,norm=plt.Normalize(-.4,5.6)); b.add_collection(lc); b.plot(*X[z].T,'*',ms=5.5,color=K,label='target',ls='',mew=0); b.plot(*Rl.T,'o',ms=2.8,color=O,label='release point',ls=''); b.plot(0,0,'s',ms=6,color='white',mec=K,label='base',ls='')
    for i in range(len(z)): b.plot(*np.stack([Rl[i],X[z][i]]).T,color=O,lw=.6,ls='-',alpha=.8)
    b.set_aspect('equal'); b.set(xlabel='East (m)',ylabel='North (m)'); b.margins(.05); b.autoscale_view(); c=f.colorbar(lc,ax=b,shrink=.62,ticks=[0,1,2,3,4,5],boundaries=np.linspace(0,5,101)); c.set_label('Speed (m/s)'); b.legend(loc='upper center',bbox_to_anchor=(.5,-.3),ncols=3,handletextpad=.1,columnspacing=.8)
    panel_letter(a,'a'); panel_letter(b,'b'); print('flight',k,len(z),sum(T[k])+.6*len(z)); save(f,'fig1_problem.pdf')
if '2' in which:
    import ctypes as ct, leg_test2 as LT
    d=np.array([4.,0.]); v0=np.array([4.,0.]); hs=np.linspace(-60,60,481); b_=np.stack([np.cos(np.radians(hs)),np.sin(np.radians(hs))],1); n=len(hs); T=LT.legs(np.tile(d/(25/3),(n,1)),np.tile(v0/5*.9999,(n,1)),b_*.8*.9999,1e-4)*5/3
    f,(a,b)=plt.subplots(1,2,figsize=(5.4,2.45),layout='constrained'); j=np.where(abs(np.diff(T))>1)[0]; seg=np.split(np.arange(n),j+1); print('jumps',[(hs[i],T[i],T[i+1]) for i in j])
    for s in seg: a.plot(hs[s],T[s],color=B,lw=1.6)
    a.set(xlabel='Direction at the end (degrees)',ylabel='Shortest flight time (s)',ylim=(0,None),xlim=(-63,63)); a.set_xticks([-60,-40,-20,0,20,40,60])
    for ang,c,l in ((19,B,'19°'),(20,O,'20°')):
        u=np.array([np.cos(np.radians(ang)),np.sin(np.radians(ang))])*4; t,A=W.guess(d,v0,u); p=np.zeros(2);v=v0.copy();Z=[p]
        for q in A:
            h=t/len(A)
            for _ in range(8): p=p+v*h/8+.5*q*(h/8)**2; v=v+q*h/8; Z.append(p)
        Z=np.array(Z); b.plot(*Z.T,color=c,lw=1.6,ls='-' if c==B else '--',label=f'arrive at {l}: {t:.1f} s'); i=int(np.argmin(abs(hs-ang))); a.plot(ang,T[i],'o' if c==B else 's',color=c,ms=5,zorder=5); print(ang,t,T[i])
    b.plot([0,4],[0,0],'o',color=K,ms=4); b.annotate('start',(0,0),xytext=(0,6),textcoords='offset points',fontsize=8,ha='center'); b.annotate('end',(4,0),xytext=(0,6),textcoords='offset points',fontsize=8,ha='center'); b.set_aspect('equal'); b.set(xlabel='x (m)',ylabel='y (m)',xlim=(-.5,4.5),ylim=(-1.5,1.9)); b.legend(loc='upper center'); panel_letter(a,'a'); panel_letter(b,'b'); save(f,'figS1_jump.pdf')
if '4' in which:                 # when is the shortest order enough
    kd=lambda r:(r['seed'],r['d'],round(r['kappa'],3),r['run']); GU={tuple(r['key']):r['start'] for r in rd('guard.jsonl')}; S6={kd(r):r['S60'] for r in rd('rule6.jsonl')}; Z=collections.defaultdict(list)          # x = -0.1: fixed points without run-in
    for r in rd('rule5.jsonl'): a=min(r['S'],GU.get(kd(r),9e9)); Z[r['seed']<0,r['d'],round(r['kappa']*.6,3) if r['run'] else -.1].append(100*(min(a,S6.get(kd(r),9e9))/min(r['F'],a)-1))
    W=collections.defaultdict(list); [W[r['d'],r['shift']].append(100*(min(r['S60'],r['start'])/min(r['F'],r['start'])-1)) for r in (rd('shift6.jsonl') if os.path.exists('shift6.jsonl') else [])]
    f,ax=plt.subplots(1,3,figsize=(5.4,2.55),layout='constrained',gridspec_kw=dict(width_ratios=[1,1,.92])); ds=sorted({k[1] for k in Z}); cm=plt.cm.viridis; H=[]; top={}; col=lambda d:cm(.05+.8*ds.index(d)/(len(ds)-1)); mk=dict(zip(ds,'osD^v'))
    for a,gr,t_ in zip(ax,(False,True),('random targets','square grids')):
        for d in ds:
            x=sorted(k[2] for k in Z if k[:2]==(gr,d)); y=[np.mean(Z[gr,d,q]) for q in x]; h,=a.plot(x[1:],y[1:],mk[d]+'-',color=col(d),ms=3.6,lw=1.3,label='%g m (%.1f)'%(d,d/(25/3))); a.plot(x[:1],y[:1],mk[d],color=col(d),mfc='w',mew=1.1,ms=4.1,zorder=5); H.append(h) if not gr else None; top[gr]=max(top.get(gr,0),max(max(Z[gr,d,q]) for q in x))
            if not gr: [a.plot([q,q],[min(Z[gr,d,q]),max(Z[gr,d,q])],color=col(d),lw=.8) for q in x]
        a.axvline(.564,color=GR,lw=.9,ls=':'); a.axhline(0,color=GR,lw=.8); a.set_title(t_,fontsize=8,loc='left'); a.set(xlabel=r'Movement $\kappa V$'+'\n(in turning radii)',xlim=(-.17,1.07)); a.set_xticks([0,.5,1.],['0','0.5','1'])
    a=ax[2]; sh=sorted({k[1] for k in W}); xs=[0.]+sh; xr=.68
    for d in sorted({k[0] for k in W}):
        y=[Z[True,d,.6]]+[W[d,q] for q in sh]; a.plot(xs,[np.mean(v) for v in y],mk[d]+'-',color=col(d),ms=3.6,lw=1.3); [a.plot([x,x],[min(v),max(v)],color=col(d),lw=.8) for x,v in zip(xs,y)]; v=Z[False,d,.6]; a.plot([xr],[np.mean(v)],mk[d],color=col(d),ms=3.6); a.plot([xr,xr],[min(v),max(v)],color=col(d),lw=.8); top['c']=max(top.get('c',0),max(max(q) for q in y)); print('shifted grid, spacing',d,[(x,round(np.mean(v),1),round(min(v),1),round(max(v),1)) for x,v in zip(xs,y)],'uniform',round(np.mean(Z[False,d,.6]),1))
    a.axhline(0,color=GR,lw=.8); a.set_title('shifted grids',fontsize=8,loc='left'); a.set(xlabel='Largest random shift\n(in spacings)',xlim=(-.06,.78)); a.set_xticks([0,.2,.4,xr],['0','0.2','0.4','unif.'])
    print('largest values',top); ax[0].set_ylabel('Extra flight time of the\nshortest routes (%)'); ax[0].set_ylim(-1.2,20.5); ax[1].set_ylim(-3.2,54); a.set_ylim(-1.8,32); f.legend(handles=H,title='Spacing of the targets (in turning radii $V^2\\!/A$)',title_fontsize=7,loc='outside upper center',ncols=5,columnspacing=1.,handlelength=1.6); [panel_letter(x,l) for x,l in zip(ax,'abc')]; save(f,'fig3_rule.pdf')
if '5' in which:                 # one satellite layout, three planners
    from real3 import load
    nm=os.environ.get('LAY','chakaria_2_precision'); cap=100; Zr,X,site=load(nm); R_={(r['name'],r['cap'],r['mode']):r for r in rd('real3.jsonl')+rd('real5.jsonl')}; f,ax=plt.subplots(1,3,figsize=(5.4,2.45),layout='constrained',sharey=True); lo_,hi_=X.min(0),X.max(0); c0=(lo_+hi_)/2; hw=max(hi_-lo_)/2+5
    for a,m,t_ in zip(ax,('lawn','method','corner'),('rows','shortest routes','corner search')):
        b,U,T,Ac=pickle.load(open('real_%s_%d_%s.pkl'%(nm,cap,m),'rb')); a.plot(*(X-c0).T,'.',ms=1.2,color=K,mew=0,zorder=3)
        for z,t,ac in zip(b,T,Ac): x,v=path(t,ac,len(z)); s_=np.hypot(*v.T); x=x-c0; lc=LineCollection(np.stack([x[:-1],x[1:]],1),cmap='viridis_r',lw=.9,array=(s_[1:]+s_[:-1])/2,norm=plt.Normalize(-.4,5.6),rasterized=True); a.add_collection(lc)
        a.set(xlim=(-hw,hw),ylim=(-hw,hw),aspect='equal',xlabel='(m)'); a.set_title('%s: %.0f s'%(t_,R_[nm,cap,m]['flight']),fontsize=8,loc='left'); print(m,R_[nm,cap,m]['flight'],R_[nm,cap,m]['hits'])
    ax[0].set_ylabel('(m)'); c=f.colorbar(lc,ax=ax,shrink=.7,ticks=[0,1,2,3,4,5],boundaries=np.linspace(0,5,101)); c.set_label('Speed (m/s)')
    for a,l in zip(ax,'abc'): panel_letter(a,l,dx=-.14)
    save(f,'fig4_real.pdf')
if '6' in which:                 # look-ahead and movement ignored
    S=rd('sweep_cont.jsonl'); SE=rd('sensor_cont.jsonl'); IG=[r for r in rd('ignore2.jsonl') if r['app']=='height']; IS=[r for r in rd('ignore2.jsonl') if r['app']=='sensor']; assert len(S)==len(IG)==48 and len(SE)==len(IS)==6
    f,(a,b)=plt.subplots(1,2,figsize=(4.4,2.5),layout='constrained')
    def line(ax,R,val,cap,col,m,ls):
        D=collections.defaultdict(list); [D[round(r['shift']/8.66,2)].append(val(r)) for r in R if r['cap']==cap]; x=sorted(D); ax.plot(x,[np.mean(D[q]) for q in x],m+ls,color=col,ms=4,lw=1.4); [ax.plot([q,q],[min(D[q]),max(D[q])],color=col,lw=.8) for q in x]
    sx=SE[0]['shift']/42.43
    for ax,R,Q_,val,col in ((a,S,SE,lambda r:100*(r['look_time']/r['true_time']-1),G2),(b,IG,IS,lambda r:100*r['ignored_missed'],O)):
        line(ax,R,val,30,col,'o','-'); line(ax,R,val,100,col,'s','--'); ax.plot(sx,np.mean([val(r) for r in Q_]),'D',mfc='w',mec=col,ms=5,mew=1.2,zorder=5); ax.set(xlim=(0,1.33)); ax.set_xticks([0,.5,1.])
    a.set_ylim(0,225); a.set_yticks([0,50,100,150,200]); a.set_ylabel('Extra flight time (%)'); b.set_ylim(0,100); b.set_ylabel('Targets missed (%)'); f.supxlabel('Movement of the release point / target spacing',fontsize=9)
    for ax,l,t_ in zip((a,b),'ab',('look-ahead','movement ignored')): ax.set_title(t_,fontsize=8,loc='left'); panel_letter(ax,l,dx=-.26,dy=1.06)
    from matplotlib.lines import Line2D as L2
    h=[L2([],[],color=K,marker='o',ms=4,lw=1.4),L2([],[],color=K,marker='s',ms=4,lw=1.4,ls='--'),L2([],[],color=K,marker='D',mfc='w',ms=5,lw=0)]; f.legend(h,['30-seed tank','100-seed tank','sensors, 25 per flight'],loc='outside upper center',ncols=3,columnspacing=1.2,handlelength=2.2); save(f,'figS4_ratio.pdf',4.4)
if 'S1' in which:              # wind (supplement)
    Z=json.load(open('windtest5.json')); f,ax=plt.subplots(1,2,figsize=(5.4,2.45),layout='constrained',sharey=True)
    for a,(xs,key,lab) in zip(ax,(((0,15,30,60,90,180),'turn','Change of wind direction (degrees)'),((.5,.75,1.,1.25,1.5,2.),'ratio','Real wind speed / forecast'))):
        for m,c,mk,ls,l in (('blind',O,'s','--','plan flown unchanged'),('slide',B,'o','-','whole plan shifted')):
            for cap,lw in ((30,1.4),(100,1.4)):
                y=[np.mean([z[m] for z in Z if z['cap']==cap and (z['ratio'],z['turn'])==((1.,q) if key=='turn' else (q,0))]) for q in xs]
                if cap==30: a.plot(xs,y,mk+ls,color=c,ms=4,lw=lw,label=l)
        y=[np.mean([z['slide_stop'] for z in Z if (z['ratio'],z['turn'])==((1.,q) if key=='turn' else (q,0))]) for q in xs]; a.plot(xs,y,'^:',color=GR,ms=4,lw=1.2,label='stop-and-drop, same shift'); a.set(xlabel=lab,ylim=(0,.9))
    ax[0].set_ylabel('Share of seeds on target'); ax[0].set_xticks([0,30,60,90,120,150,180]); f.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=3,columnspacing=1.1,handlelength=1.8); panel_letter(ax[0],'a'); panel_letter(ax[1],'b'); save(f,'figS3_wind.pdf')
if 'S4' in which:              # how a leg time is certified (supplement)
    import ctypes as ct, cvxpy as cp, free3 as F
    dd=np.ctypeslib.ndpointer(np.float64,flags='C'); S=ct.CDLL('./libdualtab.so'); S.rows.argtypes=[dd,ct.c_int,ct.c_double,ct.c_int,dd,dd]; L,Tu=F.L,F.Tu; th=np.arange(48)*2*np.pi/48; U=np.stack([np.cos(th),np.sin(th)],1)
    def rows(b0,b1,k,Tm): tb=np.zeros(4001); H=np.zeros((4001,64)); c=np.ascontiguousarray(F.cell(b0,0.,b1,k*np.pi/24)); n=S.rows(c,48,Tm,4000,tb,H); return tb[:n+1]*Tu,H[:n,:48]*L,c
    def reach(c,T,ang):
        """furthest displacement (between the centres of the cells) in direction ang that a motion of T seconds reaches, by a general convex solver"""
        n=48; h=T/Tu/n; a=cp.Variable((n,2)); v=cp.Variable((n+1,2)); u=np.array([np.cos(ang),np.sin(ang)]); con=[v[1:]==v[:-1]+h*a,cp.norm(a,axis=1)<=1,cp.norm(v,axis=1)<=1]
        for w,(rl,rh,t),e in ((v[0],c[0:3],c[6:8]),(v[n],c[3:6],c[8:10])): r=w@e; s=w@np.array([-e[1],e[0]]); con+=[r>=rl,r<=rh,s<=t,s>=-t]
        y=h*cp.sum(v[:-1],axis=0)+h*h/2*cp.sum(a,axis=0)-c[14]*(v[0]-c[10:12])+c[15]*(v[n]-c[12:14]); cp.Problem(cp.Maximize(u@y),con).solve(solver='CLARABEL'); return y.value*L
    f,(a,b)=plt.subplots(1,2,figsize=(5.4,2.6),layout='constrained',width_ratios=(1,1.25))
    T0=1.2; tb,H,c=rows(8,8,3,1.3/Tu); i=int(np.searchsorted(tb,T0)-1); Z=np.array([reach(c,tb[i+1],x) for x in np.linspace(0,2*np.pi,49)]); h=H[i]
    P=np.array([np.linalg.solve(np.stack([U[k],U[(k+1)%48]]),[h[k],h[(k+1)%48]]) for k in range(48)]); a.fill(*Z.T,color=B,alpha=.25,lw=0); a.plot(*Z.T,color=B,lw=1.); a.text(4.8,.8,'can be flown\nin 1.2 s',ha='center',va='center',fontsize=8); a.plot(*np.vstack([P,P[:1]]).T,color=K,lw=.9,ls='--')
    y=np.array([6.75,-.95]); m=U@y-h; k=int(np.argmax(m)); q=y-m[k]*U[k]; t_=np.array([-U[k][1],U[k][0]]); a.plot(*np.array([q-1.1*t_,q+1.0*t_]).T,color=O,lw=1.4); a.annotate('',y,q,arrowprops=dict(arrowstyle='-|>',color=O,lw=1.2,shrinkA=0,shrinkB=3)); a.plot(*y,'x',color=O,ms=7,mew=1.8); a.set_aspect('equal'); a.set(xlabel='x (m)',ylabel='y (m)',xlim=(2.8,7.4),ylim=(-1.6,2.9)); print('interval',tb[i],tb[i+1],'outside by',m[k],'polygon - set',(U@Z.T).max(1)-h)
    for kk,col,ls,l in ((2,B,'-','15°'),(8,O,'--','60°')):
        tb,H,c=rows(8,8,kk,5.6/Tu); y=np.array([4.,0.]); g=(U@y-H).max(1); x=.5*(tb[:-1]+tb[1:]); b.plot(x,np.minimum(g,3),color=col,ls=ls,lw=1.6,label='turn by '+l); j=int(np.argmax(g<=0)); b.plot(tb[j],0,'o' if kk==2 else 's',color=col,ms=5,zorder=5,clip_on=False); s=np.where(np.diff(np.sign(g)))[0]; print(kk,'certified',tb[j],'changes at',tb[s+1])
    b.axhline(0,color=K,lw=.8); b.set(xlabel='Duration (s)',ylabel='Outside the set by (m)',xlim=(0,5.6),ylim=(-1.,1.5)); b.legend(loc='upper right'); panel_letter(a,'a'); panel_letter(b,'b'); save(f,'figS2_cert.pdf')
