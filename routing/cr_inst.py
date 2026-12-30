"""The method on instance files of the test set or on any instance: python cr_inst.py out.jsonl seconds name ...     (sensors: VV=10 AA=3 LAMS=0,0)"""
import sys,os,json,time,pickle,numpy as np,gen as Q,cornertab as C,joint as J,price
from cornerdata import LS,TS,poly
from safepool import SafePool
from hg import hgs
B="../testset/instances/"
def rs(a): X,cap,T,th,ti,s=a; _,b=hgs((X,cap,th,s)); b=[list(map(int,z)) for z in b]; b+=[[] for _ in range(-(-len(X)//cap)-len(b))]; I=C.Inst(X/LS,T,5.); c,r,it=I.ils(b,cap,ti,s); return c*TS,r,it,[z for z in b if z]
def slope(ft,V):
    """least-squares slope kappa of the offset over the disc of velocities"""
    a=np.linspace(0,2*np.pi,72,endpoint=False); r=V*np.sqrt((np.arange(20)+.5)/20); U=np.stack([np.outer(r,np.cos(a)).ravel(),np.outer(r,np.sin(a)).ravel()],1); o=Q.offv(ft,U); return float(((o-o.mean(0))*U).sum()/(U**2).sum())
if __name__=="__main__":
    out,sec=sys.argv[1],float(sys.argv[2]); done={r["name"] for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    with SafePool(2) as pool:
        for nm in sys.argv[3:]:
            if nm in done: continue
            I=json.load(open(B+nm+".json")); X=np.array(I["targets"],float); ft=poly(I); lam,cap=I["weight"],I["capacity"]; assert abs(Q.V-I["v_max"])<1e-9 and abs(Q.A-I["a_max"])<1e-9; t=time.time(); n=len(X); A=[]; kap=slope(ft,Q.V); T=price.table(kap,I["run_in"],Q.V,Q.A)
            for r in range(max(1,round(sec/(.2*n)))):
                for c,b,it,b0 in pool.map(rs,[(X,cap,T,.2*n/12,.15*n,2*r+i+1) for i in range(2)],chunksize=1):
                    for y,c_ in ((b,c),(b0,-1.)):          # the shortest routes are tried as well, so the method cannot end behind them
                        y,H=Q.start_light(X,y,ft,lam); z=Q.tune(X,y,H,nm,ft,lam,pool)
                        if z is not None: A.append((z[0]+180*len(y),z[1],y,z[2],z[3],z[4],c_))
            v=min(A,key=lambda a:a[0]); r=dict(name=nm,n=n,kappa=round(kap,3),score=v[0],flight=v[1],k=len(v[2]),guard=bool(v[6]<0),all=[round(a[0],2) for a in A],table=[round(a[6],1) for a in A],sec=round(time.time()-t)); open(out,"a").write(json.dumps(r)+"\n"); pickle.dump(v[2:6],open("crinst_%s.pkl"%nm,"wb")); print(r,flush=True)
