"""Where does the full corner formula help for the objects of the paper?  Planting grids for a 150 g object from 10, 20 and 40 m (5 m/s) and from 30 m (sensors, 10 m/s), true fall offsets with wind, run-in 0.6 s, only flight time.
Spacing 1.3, 2 and 3 turning radii V^2/A, two shapes each.  All cases were fixed before the first run and all are reported.
S60 = shortest routes (ten runs of 10 s), F = the method (two runs of 40 s from the first two of these routes, price.py), P = the same search with a plain turn penalty, whose price was chosen before on three other grids of the same object.  Negative prices, which reward corners, are allowed.  If the best price is negative and the best one of the others is above zero, P0 is the search with the latter; with a price of zero the search has only distances, like S60.
lin = linear offset with kappa = 5/3 s: the plain penalty with its best price on the eight wide grids of widegrid.py and rule5.py, for which F and S60 are there.
python objgrid.py tune object | run object        objects: h10 h20 h40 lin s25 s100   (s25, s100: sensors with a tank of 25 and 100, VV=10 AA=3)   -> objtune.jsonl, objgrid.jsonl"""
import sys,os,json,time,pickle; os.environ["LAMS"]="0,0"
import numpy as np,gen as Q,price,turntab as T,cornertab as C
from cornerdata import LS,TS
from cr_inst import slope
from safepool import SafePool
from hg import hgs
from rule import turn,lin
from rule6 import routes
OB=dict(h10=(10.,100),h20=(20.,100),h40=(40.,100),lin=(0.,100),s25=(30.,25),s100=(30.,100)); DL=.6; SP=(1.3,2.,3.); PRICES=dict(h10=(-.3,-.2,-.1,0.,.1,.25),s25=(-.3,-.2,-.1,0.,.1,.25),s100=(-.3,-.2,-.1,0.,.1,.25),lin=(-.45,-.3,-.2,-.1,0.,.1),h20=(-.6,-.45,-.3,-.2,-.1,0.),h40=(-.6,-.45,-.3,-.2,-.1,0.))
def rs(a): X,b,W,cap,tl,s=a; b=[list(z) for z in b]; b+=[[] for _ in range(-(-len(X)//cap)-len(b))]; I=C.Inst(X/LS,W,5.); c,r,it=I.ils(b,cap,tl,s); return c*TS,r,it
def val(X,b,ft,key,pool):
    b,H=Q.start_light(X,[list(map(int,z)) for z in b if len(z)],ft,0.); t=Q.tune(X,b,H,key,ft,0.,pool); return None if t is None else (t[1],b,t[2])
best=lambda L: min([x for x in L if x is not None],key=lambda x:x[0])
def grid(nx,ny,sp): return 5.+sp*Q.V**2/Q.A*np.array([(i,j) for i in range(nx) for j in range(ny)],float)
if __name__=="__main__":
    m,ob=sys.argv[1:3]; h,cap=OB[ob]; sen=ob[0]=="s"; assert Q.V==(10. if sen else 5.) and Q.A==3.; ft=lin(5/3) if ob=="lin" else Q.ftof(h,5.2,dict(mass=.15,density=1200.))[:3]; kap=slope(ft,Q.V); PR=PRICES[ob]; out="objtune.jsonl" if m=="tune" else "objgrid.jsonl"
    D=[r for r in map(json.loads,open(out)) if r["ob"]==ob] if os.path.exists(out) else []; put=lambda r:(open(out,"a").write(json.dumps(r,default=float)+"\n"),print(r,flush=True))
    if m=="tune":
        nx,ny=(14,14) if sen else (17,17)
        for sp in SP:
            if sp in {r["sp"] for r in D}: continue
            with SafePool(2) as pool:
                t0=time.time(); X=grid(nx,ny,sp); B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in (1,2)],chunksize=1)]; Z=pool.map(rs,[(X,B[0],T.price(p),cap,20.,1) for p in PR],chunksize=1); A=[val(X,z[1],ft,ob,pool) for z in Z]; put(dict(ob=ob,sp=sp,nx=nx,ny=ny,kappa=kap,agility=kap*Q.A/Q.V,start=best([val(X,b,ft,ob,pool) for b in B])[0],price=PR,time=[None if a is None else a[0] for a in A],sec=round(time.time()-t0)))
    else:
        R=[r for r in map(json.loads,open("objtune.jsonl")) if r["ob"]==ob]; assert len(R)==3; loss=[np.mean([r["time"][i]/min(r["time"]) for r in R]) for i in range(len(PR))]; p=PR[int(np.argmin(loss))]; p0=min((l,q) for l,q in zip(loss,PR) if q>=0)[1]; print(ob,"kappa %.3f"%kap,"price of the plain penalty",p,"best one that is not negative",p0,"mean loss on the tuning grids",[round(100*(x-1),2) for x in loss],flush=True)
        if ob=="lin":
            W={(r["nx"],r["d"]):r for r in map(json.loads,open("widegrid.jsonl"))}; F5={(r["seed"],r["d"]):r for r in map(json.loads,open("rule5.jsonl")) if abs(r["kappa"]-5/3)<.01 and r["run"]==.6}; G5={tuple(r["key"]):r for r in map(json.loads,open("guard.jsonl"))}
            for nx,ny,d in [(20,15,15.),(20,15,26.)]+[(r["nx"],r["ny"],r["d"]) for r in W.values()]:
                if (nx,d) in {(r["nx"],r["d"]) for r in D}: continue
                with SafePool(2) as pool:
                    t0=time.time(); X=5.+d*np.array([(i,j) for i in range(nx) for j in range(ny)],float); new=(nx,d) in W; B=routes(X,"wide_%d_%g"%(nx,d) if new else "-1_%g"%d,pool); start=best([val(X,b,ft,ob,pool) for b in B[:2]])[0]; Z=pool.map(rs,[(X,B[i],T.price(p),cap,40.,i+1) for i in range(2)],chunksize=1); v=best([val(X,z[1],ft,ob,pool) for z in Z]); put(dict(ob=ob,nx=nx,ny=ny,sp=d*3/25,d=d,cap=cap,kappa=kap,agility=1.,run=DL,F=(W[nx,d] if new else F5[-1,d])["F"],start=start,price=p,P=v[0],P_len=turn(X,v[1]),sec=round(time.time()-t0)))
            sys.exit()
        for nx,ny in ((20,10),(25,8)) if sen else ((20,15),(25,12)):
            for sp in SP:
                if (nx,sp) in {(r["nx"],r["sp"]) for r in D}: continue
                with SafePool(2) as pool:
                    t0=time.time(); X=grid(nx,ny,sp); B=[[list(map(int,z)) for z in b if len(z)] for _,b in pool.map(hgs,[(X/LS,cap,10.,s) for s in range(1,11)],chunksize=1)]; A=[val(X,b,ft,ob,pool) for b in B]; v=best(A); r=dict(ob=ob,nx=nx,ny=ny,sp=sp,d=sp*Q.V**2/Q.A,cap=cap,kappa=kap,agility=kap*Q.A/Q.V,run=DL,S60=v[0],S60_len=turn(X,v[1]),start=best(A[:2])[0],price=p,price0=p0); o=dict(X=X,S60=v)
                    for nm,W in [("F",price.table(kap,DL,Q.V,Q.A)),("P",T.price(p))]+([("P0",T.price(p0))] if p<0<p0 else []): Z=pool.map(rs,[(X,B[i],W,cap,40.,i+1) for i in range(2)],chunksize=1); G=[val(X,z[1],ft,ob,pool) for z in Z]; v=best(G); r[nm]=v[0]; r[nm+"_len"]=turn(X,v[1]); r[nm+"_all"]=[round(a[0],1) for a in G if a is not None]; o[nm]=v
                    r["sec"]=round(time.time()-t0); put(r); pickle.dump(o,open("obj_%s_%d_%g.pkl"%(ob,nx,sp),"wb")); F=min(r["F"],r["start"]); print("   penalty %+.2f%%  shortest %+.2f%% behind the method"%(100*(min(r["P"],r["start"])/F-1),100*(r["S60"]/F-1)),flush=True)
