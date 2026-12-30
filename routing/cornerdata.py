"""Leg costs that depend on the corners.  Random short flights are optimised with free velocities; every inner leg gives one value of
h(d, a, b) = time from one release to the next (+ accuracy penalty of the second one), d = distance of the targets, a, b = signed corners of the route before and after the leg.
python cornerdata.py name flights          names: seed12.5, seed6.4 (weight of a hit), lin<kappa>, k<kappa>d<run-in>, sensor (with VV=10 AA=3 LAMS=0,0)"""
import sys,time,pickle,json,os,numpy as np,multiprocessing as mp
import gen as Q
from safepool import SafePool
FITS=pickle.load(open("fits.pkl","rb")); M=14; START=os.environ.get('START','dp'); LS,TS=(Q.V**2/Q.A)/(25/3),(Q.V/Q.A)/(5/3)          # lengths and times are stored in units in which the vehicle has 5 m/s and 3 m/s^2
def lin(k): co=np.zeros((len(Q.EX),2)); co[Q.EX.index((1,0))]=(k,0.); co[Q.EX.index((0,1))]=(0.,k); return Q.EX,co,np.array([1.,0.,0.])
def poly(I):
    """offset and hit rate of an instance file; the file has them for velocities divided by the top speed"""
    V=I["v_max"]; assert [tuple(x) for x in I["offset_powers"]]==list(Q.EX); return Q.EX,np.c_[I["offset_x"],I["offset_y"]]/np.array([V**(i+j) for i,j in Q.EX])[:,None],np.array(I["p_hit"])/np.array([1.,V**2,V**4])
def app(nm):
    """[(key, offset and hit rate, weight, run-in)]"""
    if nm.startswith("seed"): lam=float(nm[4:]); return [("app%s%g"%(s,lam),FITS[s],lam,.6) for s in ("Chakaria","Nijhum Dwip")]
    if nm=="sensor": I=json.load(open("../testset/instances/sensor_n200_c25_0.json")); return [("sensor",poly(I),0.,I["run_in"])]
    if nm.startswith("lin"): k=float(nm[3:]); return [("lin%g"%k,lin(k),0.,.6)]
    if nm.startswith("k"): k,run=map(float,nm[1:].split("d")); return [(nm,lin(k),0.,run)]          # k<kappa>d<run-in>
def walk(g,smax=30.):
    s=np.exp(g.uniform(np.log(1.5),np.log(smax))); ty=g.integers(4); d=s*np.exp(g.normal(0,.4,M-1)) if ty else np.full(M-1,s)
    if ty==0: a=g.choice([0.,90.,-90.,180.],M-1,p=[.6,.18,.18,.04])+g.normal(0,2.,M-1)
    elif ty==1: a=g.normal(0,30.,M-1)
    elif ty==2: a=g.normal(0,75.,M-1)
    else: a=g.uniform(-180,180,M-1)
    th=np.radians(g.uniform(0,360)+np.cumsum(a)); p0=g.uniform(5,150)*(lambda t: np.array([np.cos(t),np.sin(t)]))(g.uniform(0,2*np.pi)); return np.vstack([p0,p0+np.cumsum(np.c_[np.cos(th),np.sin(th)]*d[:,None],0)])
def corners(X):
    p=np.vstack([[0,0],X,[0,0]]); v=np.diff(p,axis=0); d=np.hypot(*v.T); t=np.arctan2(v[:,1],v[:,0]); a=np.degrees((np.diff(t)+np.pi)%(2*np.pi)-np.pi); return d,a
def legs(a):
    sd,(key,ft,lam,run)=a; X=walk(np.random.default_rng(sd))*LS; p=np.vstack([[0,0],X,[0,0]]); t=p[2:]-p[:-2]; t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]
    if START=="dp":
        b,H=Q.start_light(X,[list(range(len(X)))],ft,lam,run); X=X[b[0]]; U0=H[0]
    else: U0=t*float(START)*Q.V
    ok,u,T,_,_,_=Q.tr((X,U0,key,ft,lam,run))
    if not ok: return None
    d,c=corners(X); y=np.asarray(T,float).copy(); y[:-1]+=run+Q.pen(ft,lam,u); return d/LS,c,y/TS
if __name__=="__main__":
    nm,n=sys.argv[1],int(sys.argv[2]); A=app(nm); t=time.time()
    R=[]
    with SafePool(2) as P:
        for k in range(0,n,200): R+=[r for r in P.map(legs,[(10**6+i,A[i%len(A)]) for i in range(k,min(n,k+200))]) if r is not None]
    pickle.dump(R,open("corner_%s.pkl"%nm,"wb")); print(nm,"flights",len(R),"of",n,"stuck",P.stuck,"%.0f s"%(time.time()-t))
