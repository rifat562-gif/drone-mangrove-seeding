"""Second computation of the certified leg times from dual values alone (weak duality, dualtab.c), compared with the table of free3.py.  No entry of the second table may be shorter.
python dualtab.py table [parts]   all 100 pairs of speed bands (about 45 minutes on 2 cores), or only some, for example 9,9;0,3        -> dualtab.jsonl
python dualtab.py base            the legs from and to the base of all 41 fields with a bound, one by one (about 4 minutes)             -> dualbase.jsonl"""
import sys,os,time,json,ctypes as ct,numpy as np,free3 as F,experiments as E,cert_b as K
d=np.ctypeslib.ndpointer(np.float64,flags="C"); f=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); S=ct.CDLL("./libdualtab.so"); S.pairs.argtypes=[ct.c_int,d,ct.c_int,ct.c_double,ct.c_int,ct.c_double,f,d]; S.confirm_all.argtypes=[ct.c_int,d,d,d,d,I]
def out(fn,r): open(fn,"a").write(json.dumps(r)+"\n"); print(r,flush=True)
def one(OLD,a,b,ks=range(25)):
    """programs: number of convex problems; dual_minus_used: largest dual value minus the value used for h_T (units V^2/A), dual_above: how often it is larger; dual_minus_motion: smallest dual value minus the value of the motion that the solver found (slightly negative values are possible, because the solver allows 0.02 % more speed); new_starts: problems in which the solver had to start again; lower, higher: entries of the second table that are shorter or longer"""
    o=np.empty((len(ks),F.NG,F.NG),np.float32); st=np.zeros((len(ks),6)); t=time.time(); S.pairs(len(ks),np.ascontiguousarray([F.cell(a,0.,b,k*np.pi/24) for k in ks]),48,F.TM,F.NG,F.WG,o,st); new=np.floor(o*1000).astype(np.int32); df=new-np.stack([OLD[a,b,k] for k in ks]).astype(np.int32)
    out("dualtab.jsonl",dict(a=a,b=b,ks=[int(k) for k in ks],programs=int(st[:,0].sum()),dual_minus_used=float(st[:,1].max()),dual_above=int(st[:,2].sum()),dual_minus_motion=float(st[:,4].min()),start=float(st[:,3].max()),new_starts=int(st[:,5].sum()),lower=int((df<0).sum()),lowest=int(df.min()),higher=int((df>0).sum()),highest=int(df.max()),entries=int(df.size),sec=round(time.time()-t)))
def base():
    G=[]; certs=K.certs
    def keep(P,C,cap=9.,res=.01): v=certs(P,C,cap,res); G.append((np.array(P,float),np.array(C,float),v.copy())); return v
    F.K.certs=keep
    for nm in ["nijhum_dwip_2_precision"]+["%s_%d"%(s,k) for k in range(20) for s in "CN"]:
        if nm.startswith("nijhum"): from real3 import load; _,X,site=load(nm)
        else: site={"C":"Chakaria","N":"Nijhum Dwip"}[nm[0]]; X=E.field(int(nm.split("_")[1]))
        ft=F.FT[site]; R=np.ascontiguousarray(X[:,None]/F.L-F.offn(ft,F.UV)); A=np.ascontiguousarray(R-.6*5/F.L*F.UV); G.clear(); F.base(R,A,np.zeros(F.D)); r=dict(name=nm,legs=0,confirmed=0)
        if G: P,C,v=G[0]; o=np.zeros(len(v)); c=np.zeros(len(v),np.int32); S.confirm_all(len(v),np.ascontiguousarray(P),np.ascontiguousarray(C),np.ascontiguousarray(v),o,c); q=(v-o)*F.Tu; r=dict(name=nm,legs=len(v),confirmed=int((q<=1e-9).sum()),largest_rest=float(q.max()),programs=int(c.sum()))
        out("dualbase.jsonl",r)
if __name__=="__main__":
    if sys.argv[1]=="base": base()
    else:
        OLD=np.load("ctab/free3.npy",mmap_mode="r"); done={(r["a"],r["b"]) for r in map(json.loads,open("dualtab.jsonl"))} if os.path.exists("dualtab.jsonl") else set()
        for a,b in ([tuple(map(int,x.split(","))) for x in sys.argv[2].split(";")] if len(sys.argv)>2 else [(a,b) for a in range(F.NB) for b in range(F.NB)]):
            if (a,b) not in done: one(OLD,a,b)
