"""Our search on general GVRP data: demands, fixed fleet K (extra vehicles cost BIG). Same core as pg3."""
import ctypes as ct,numpy as np,time
lib=ct.CDLL("./libpgd.so"); F=np.ctypeslib.ndpointer(np.float32,flags="C"); I=np.ctypeslib.ndpointer(np.int32,flags="C"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); i,D=ct.c_int,ct.c_double
lib.set_data.argtypes=[i,i,F,F,F]; lib.set_demand.argtypes=[d,D,i]; lib.route_cost.argtypes=[I,i]; lib.route_cost.restype=D; lib.route_heads.argtypes=[I,i,I]; lib.route_heads.restype=D
lib.split.argtypes=[I,i,i,D,D,I,ct.POINTER(i)]; lib.split.restype=D
lib.ils.argtypes=[i,i,i,D,D,I,I,I,i,d,D,ct.c_uint,i,i,D,d,i,ct.POINTER(i),ct.POINTER(ct.c_long)]; lib.ils.restype=D
def solve(C,st,en,q,Q,K,tl,seed=1,big=None,temp0=None,rmin=2,rmax=10,ext=4,starts=30,turn=None):
    t0=time.time(); n=len(st); C,st,en=[np.ascontiguousarray(z,np.float32) for z in (C,st,en)]; q=np.ascontiguousarray(q,float); lib.set_data(n,C.shape[2],C,st,en); lib.set_demand(q,float(Q),K)
    cm=C.min((2,3)).astype(float); np.fill_diagonal(cm,1e9); sy=np.minimum(cm,cm.T); kn=min(15,n-1); nbr=np.ascontiguousarray(np.argsort(sy,1)[:,:kn],np.int32); rng=np.random.default_rng(seed); big=big or 20*np.median(st.min(1)+en.min(1)); best=None
    # start: nearest-neighbour giant tours cut by exact split; more routes than K are charged
    for s in range(starts):
        left=set(range(n)); u=int(rng.integers(n)); o=[u]; left.remove(u)
        while left: L=np.array(list(left)); c=cm[o[-1],L]*rng.uniform(1,1.3,len(L)); u=int(L[np.argmin(c)]); o.append(u); left.remove(u)
        o=np.array(o,np.int32); cuts=np.zeros(n+1,np.int32); ns=i(0); v=lib.split(o,n,n,1e29,float(big)*.05 if turn is None else turn,cuts,ct.byref(ns)); k=ns.value; e=list(cuts[:k])+[n]; r=[o[e[j]:e[j+1]] for j in range(k)]; v=v+big*max(0,k-K)
        if best is None or v<best[0]: best=(v,r)
    R=max(len(best[1]),K)+ext; rt=np.zeros((R,n),np.int32); ln=np.zeros(R,np.int32)
    for k,r in enumerate(best[1]): rt[k,:len(r)]=r; ln[k]=len(r)
    h=np.zeros(8000); nh=i(0); it=ct.c_long(0); base=np.median(sy.min(1))
    o=lib.ils(n,R,n,1e29,float(big if turn is None else turn),rt,ln,nbr,kn,np.zeros((n,2)),max(tl-(time.time()-t0),.5),seed,rmin,min(rmax,kn),float(temp0 or .3*base),h,4000,ct.byref(nh),ct.byref(it)); return o,[rt[k,:ln[k]].copy() for k in range(R) if ln[k]],it.value,h[:2*nh.value].reshape(-1,2)
