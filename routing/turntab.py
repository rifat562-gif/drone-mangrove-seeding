"""Is the learned table needed?  The same search with a plain turn penalty: cost of a leg = d/V + a + b (|corner before| + |corner after|).
a and b are fitted to the same flights as the table, and b is then multiplied by FAC (environment, chosen on the tuning fields).
python turntab.py tune | pick | main | real"""
import sys,os,json,pickle,time,numpy as np,cr,cornertab as C,experiments as E
from safepool import SafePool
FAC=float(os.environ.get("FAC","1")); NM={30:"seed12.5",100:"seed6.4"}
def huber(x,y):
    A=np.c_[np.ones(len(x)),x]; w=np.ones(len(x))
    for _ in range(20): q=np.linalg.lstsq(A*w[:,None]**.5,y*w**.5,rcond=None)[0]; e=abs(y-A@q); s=1.5*np.median(e)+1e-3; w=np.minimum(1.,2*s/np.maximum(e,1e-9))
    return q,float(np.abs(y-A@q).mean())
def fit(nm,V=5.):
    if not os.path.exists("corner_%s.pkl"%nm): return json.load(open("turnfit_all.json"))[nm]          # result of this fit, for use without the flights of cornerdata.py
    R=pickle.load(open("corner_%s.pkl"%nm,"rb")); a=[];y=[];a2=[];y2=[]
    for d,c,t in R: k=np.arange(1,len(d)-1); a.append(abs(c[k-1])+abs(c[k])); y.append(t[k]-d[k]/V); a2+=[abs(c[0]),abs(c[-1])]; y2+=[t[0]-d[0]/V,t[-1]-d[-1]/V]
    return huber(np.concatenate(a),np.concatenate(y))+huber(np.array(a2),np.array(y2))
def tab(nm,fac):
    (a,b),e,(a0,b0),e0=fit(nm); y=np.arange(C.NA)*15.; z=abs(np.arange(C.NB)-12)*15.
    return np.broadcast_to(a+fac*b*(y[:,None]+z[None]),(C.ND,C.NA,C.NB)).astype(np.float32).copy(),np.broadcast_to(a0+fac*b0*y,(C.ND,C.NA)).astype(np.float32).copy()
def price(p):
    """turn penalty from a price: p in V/A per right angle, for V = 5 m/s and A = 3 m/s^2; half of a corner is counted in each of the two legs that meet there"""
    w=p*(5/3)/90.; y=np.arange(C.NA)*15.; z=abs(np.arange(C.NB)-12)*15.; return np.broadcast_to(w/2*(y[:,None]+z[None]),(C.ND,C.NA,C.NB)).astype(np.float32).copy(),np.broadcast_to(w/2*y,(C.ND,C.NA)).astype(np.float32).copy()
PRICE=os.environ.get("PRICE"); TAG=os.environ.get("TAG",""); CAPS=[int(x) for x in os.environ.get("CAPS","30,100").split(",")]          # PRICE: one number in V/A per right angle instead of the fitted factor, TAG: added to the names of the result files, CAPS: tanks
TURN={k:price(float(PRICE)) if PRICE else tab(v,FAC) for k,v in NM.items()}; cr.tab=lambda site,cap: TURN[30 if cap<=30 else 100]          # set before the pool is made, so the workers have it too
def out(f,r): open(f,"a").write(json.dumps(r)+"\n"); print({k:v for k,v in r.items() if k!="tries"},flush=True)
def done(f,*k): return {tuple(r[x] for x in k) for r in map(json.loads,open(f))} if os.path.exists(f) else set()
if __name__=="__main__":
    m=sys.argv[1]
    if m=="fit":
        r={}
        for v in list(NM.values())+["sensor"]+["lin%g"%k for k in (0,.333333,.666667,1,1.66667)]: (a,b),e,(a0,b0),e0=fit(v); r[v]=dict(right_angle=180*b,straight=a,mae=e,first_last=dict(right_angle=90*b0,straight=a0,mae=e0)); print(v,r[v])          # seconds, in units of 5 m/s and 3 m/s^2 (V/A = 1.667 s)
        json.dump(r,open("turnfit.json","w"),indent=1)
    elif m=="tune":
        from cornertune import field,grid
        for k,X in ((("f",300),field(300)),(("f",301),field(301)),(("g",1),grid(1)),(("g",2),grid(2))):
            if (k[0],k[1],FAC) in done("turntune%s.jsonl"%TAG,"kind","s","fac"): continue
            with SafePool(2) as pool: q,r=cr.plan(X,"Chakaria",100,.1*len(X),1,pool)
            out("turntune%s.jsonl"%TAG,dict(kind=k[0],s=k[1],fac=float(PRICE) if PRICE else FAC,n=len(X),**r))
    elif m=="pick":
        R=[json.loads(l) for l in open("turntune%s.jsonl"%TAG)]; F=sorted({r["fac"] for r in R}); b={(r["kind"],r["s"]):min(x["final"]-180*x["k"] for x in R if (x["kind"],x["s"])==(r["kind"],r["s"])) for r in R}
        v={f:np.mean([(r["final"]-180*r["k"])/b[r["kind"],r["s"]] for r in R if r["fac"]==f]) for f in F}; print(min(v,key=v.get)); print({f:round(100*(x-1),2) for f,x in v.items()},file=sys.stderr)
    elif m=="main":
        for sd in range(20):
            for cap in CAPS:
                if (cap,sd) in done("turn_main%s.jsonl"%TAG,"cap","seed"): continue
                with SafePool(2) as pool: q,r=cr.plan(E.field(sd),"Chakaria",cap,60.,sd,pool)
                out("turn_main%s.jsonl"%TAG,dict(site="Chakaria",cap=cap,seed=sd,fac=float(PRICE) if PRICE else FAC,**r))
    elif m=="real":
        from real3 import NAMES,load
        for nm in NAMES:
            Z,X,site=load(nm); n=len(X)
            for cap in CAPS:
                if (nm,cap) in done("turn_real%s.jsonl"%TAG,"name","cap"): continue
                with SafePool(2) as pool: q,r=cr.plan(X,site,cap,.2*n,1,pool)
                out("turn_real%s.jsonl"%TAG,dict(name=nm,n=n,cap=cap,site=site,fac=float(PRICE) if PRICE else FAC,**r)); pickle.dump((q.r,q.U,q.T,q.Ac),open("real_%s_%d_turn%s.pkl"%(nm,cap,TAG),"wb"))
