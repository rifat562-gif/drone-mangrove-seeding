"""Bound for the 20-target fields with exact routes (no repeated targets, every target once): only the cells are left as a relaxation. Three cell sizes. python exactcells.py main | small"""
import sys,json,glob,time,gc,ctypes as ct,numpy as np,free3 as F,fine_cells as C
h=np.ctypeslib.ndpointer(np.uint16,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); L=ct.CDLL("./libexactcells.so"); PP=ct.POINTER(ct.c_void_p)
L.coarse.argtypes=[ct.c_int,h,h,h,h,ct.c_uint16,h,PP]; L.coarse.restype=ct.c_double; L.marks.argtypes=[ct.c_int,h,h,h,ct.c_uint32,PP,PP]; L.marks.restype=ct.c_longlong; L.fine.argtypes=[ct.c_int,ct.c_int,I,h,h,h,h,PP,h,ct.POINTER(ct.c_longlong)]; L.fine.restype=ct.c_double; L.freep.argtypes=[ct.c_void_p]
from math import comb
NK=[0]+[comb(20,k) for k in range(1,11)]
def mats(p):
    """[i][j][a][b] in ms, rounded down"""
    n,D=p.n,p.D; M=np.full((n,n,D,D),65535,np.uint16)
    for j in range(n):
        for w in range(p.nb): x=p.Cn[j,w]; M[p.nbr[j,w],j]=np.where(x==65535,6553,x//10)
    fl=lambda z: np.ascontiguousarray(np.clip(np.floor(z*1000-1e-3),0,65535),np.uint16); return M,M.min(3).copy(),fl(p.st),fl(p.en)
def names():
    for fn in sorted(glob.glob("../testset/instances/*_n20_c10_*.json")):
        Z=json.load(open(fn)); s=json.load(open(fn.replace("instances","solutions")))["score"]; yield Z["name"],"Chakaria" if "chakaria" in fn else "Nijhum Dwip",np.array(Z["targets"],float),Z["weight"],s
if __name__=="__main__":
    L1=C.Level(0); g=C.groups(); only=sys.argv[2:] 
    for nm,site,X,lam,s in names():
        if only and nm not in only: continue
        t=time.time(); L1.load(); b0=F.Bound(site,X,lam); b0.D=F.D; b0.add=F.adds(F.FT[site],lam); p1=C.Prob(L1,site,X,lam,b0); UB=int(np.ceil((s-360)*1000))+1; best=np.zeros(NK[10],np.uint16); r=dict(name=nm,plan=s)
        if sys.argv[1]=="main":
            q=C.pool(p1,g); Mq=mats(q); Dq=q.D; M=mats(p1); del b0,p1,q,L1.tb,L1.H; F._T=None; gc.collect(); r["merged"]=360+L.coarse(Dq,*Mq,65535,best,None)/1000; print("merged",r["merged"],round(time.time()-t),"s",flush=True)
            keep=(ct.c_void_p*11)(); mk=(ct.c_void_p*11)(); v=L.coarse(330,*M,65535,best,keep); r["main"]=360+v/1000; print("main",r["main"],round(time.time()-t),"s",flush=True); a=L.marks(330,M[0],M[3],best,UB,keep,mk); r["alive"]=int(a); r["states"]=330*sum(k*NK[k] for k in range(1,11))
            for k in range(1,11): z=np.ctypeslib.as_array(ct.cast(mk[k],ct.POINTER(ct.c_uint8)),(NK[k]*k*330,)); np.save("ctab/mk_%s_%d.npy"%(nm,k),np.packbits(z)); L.freep(mk[k])
            open("exactcells_main.jsonl","a").write(json.dumps(r)+"\n")
        else:
            del L1.tb,L1.H,b0; F._T=None; gc.collect(); L2=C.Level(1); L2.load(); p2=C.Prob(L2,site,X,lam,p1); del L2.tb,L2.H,p1.Cn; gc.collect(); M=mats(p2); del p2.Cn; gc.collect(); ch=np.array([np.flatnonzero(L2.par==c) for c in range(330)],np.int32); Z=[np.zeros(1,np.uint8)]+[np.ascontiguousarray(np.unpackbits(np.load("ctab/mk_%s_%d.npy"%(nm,k)))[:NK[k]*k*330]) for k in range(1,11)]; mk=(ct.c_void_p*11)(*[z.ctypes.data for z in Z]); c=ct.c_longlong(0); v=L.fine(330,1320,ch,*M,mk,best,ct.byref(c)); r["small"]=360+min(v,UB)/1000; r["fine_states"]=c.value; r["best"]=float(v); np.save("ctab/best2_%s.npy"%nm,best); open("exactcells_small.jsonl","a").write(json.dumps(r)+"\n"); del M,Z; gc.collect()
        print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},{k:round(100*(s-r[k])/(s-360),1) for k in ("merged","main","small") if k in r},round(time.time()-t),"s",flush=True)
