"""Final values of the lower bounds at the prices that bounds6.py found (../results/prices.npz), for the least number of flights and up to three more.  About one minute per field, 4.2 GB of memory; needs the leg table of free3.py.
A bound is valid for any prices, so nothing has to be searched here.  Every target outside the 22 nearest that is more than 2.5 V^2/A away gets the closed form only.   python bounds_final.py out.jsonl [name name ..]"""
import sys,os,time,json,numpy as np,bounds6 as B,free3 as F,experiments as E
class Bound(B.Bound):
    def __init__(q,site,X,lams,nb=22):
        B.load(); ft=F.FT[site]; L,Tu,D=F.L,F.Tu,F.D; q.n=n=len(X); q.lams=lams; q.add=np.ascontiguousarray([F.adds(ft,l) for l in lams]); q.R=R=np.ascontiguousarray(X[:,None]/L-F.offn(ft,F.UV)); A=np.ascontiguousarray(R-.6*5/L*F.UV); nl=len(lams)
        q.cma=np.empty((nl,n,n,D),np.float32); q.cmb=q.cma.copy(); Y=np.ascontiguousarray(X/L); W=np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)); B.G.build_min(n,D,nl,R,A,F.PS,F.PH,q.add,Tu,Y,np.zeros((n,n),np.uint8),q.cma,q.cmb); q.cmin=np.ascontiguousarray(q.cmb.min(3)); np.fill_diagonal(W,1e9); q.nb=nb=min(nb,n-1)
        q.nbr=np.ascontiguousarray(np.argsort(W,0)[:nb].T,np.int32); q.near=np.zeros((n,n),np.uint8); q.near[q.nbr,np.arange(n)[:,None]]=1; q.Cn=np.empty((n,nb,D,D),np.uint16); q.rm=np.empty((n,nb,D),np.uint16); B.G.build_near(n,D,nb,q.nbr,R,A,F.PS,F.PH,Tu,q.Cn,q.rm)
        s0,q.en=F.base(R,A,np.zeros(D)); q.st=[np.ascontiguousarray(s0+a[None],np.float32) for a in q.add]; q.z=np.zeros((1,1,1),np.float32)
if __name__=="__main__":
    P=np.load("prices.npz"); out=sys.argv[1]; done={r["name"] for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    for nm in sys.argv[2:] or ["nijhum_dwip_2_precision"]+["%s_%d"%(s,k) for k in range(20) for s in "CN"]:
        if nm in done: continue
        if nm.startswith("nijhum"): from real3 import load; _,X,site=load(nm)
        else: site={"C":"Chakaria","N":"Nijhum Dwip"}[nm[0]]; X=E.field(int(nm.split("_")[1]))
        b=Bound(site,X,[12.5,6.4,0.])
        for Q,l,tag in ((30,0,"obj"),(30,2,"time"),(100,1,"obj"),(100,2,"time")): v,o=b.final(l,Q,P["%s_%d_%s"%(nm,Q,tag)]); r=dict(name=nm,site=site,n=len(X),cap=Q,lam=b.lams[l],what=tag,bound=float(v),flights={int(k):float(x) for k,x in o.items()}); open(out,"a").write(json.dumps(r)+"\n"); print(r,flush=True)
