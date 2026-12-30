"""Pool that survives a solver call that never returns: the stuck worker is stopped and that one trial counts as failed."""
import multiprocessing as mp,time
class SafePool:
    def __init__(q,n=2): q.n=n; q.p=mp.Pool(n); q.stuck=0
    def __enter__(q): return q
    def __exit__(q,*a): q.p.terminate()
    def map(q,fn,items,chunksize=1):
        items=list(items); lim={"tune":8.,"go":1e9,"rs":1e9,"hgs":1e9,"legs":6.}.get(fn.__name__,90.); fail={"tune":(1e9,None,None,None),"tr":(False,None,None,0,0,None),"whole":None,"legs":None}.get(fn.__name__,"raise"); out=[None]*len(items); left=list(range(len(items))); first=True
        while left:
            F={k:q.p.apply_async(fn,(items[k],)) for k in (left if first else left[:1])}; last=time.time(); wait=dict(F)
            while wait:
                for k in [k for k,f in wait.items() if f.ready()]: out[k]=wait.pop(k).get(); last=time.time()
                if wait and time.time()-last>lim: break
                if wait: next(iter(wait.values())).wait(.02)
            if wait:
                q.p.terminate(); q.p.join(); q.p=mp.Pool(q.n); q.stuck+=1
                if not first:
                    if fail=="raise": raise RuntimeError("stuck in "+fn.__name__)
                    out[left[0]]=fail; left=left[1:]; continue
                left=sorted(wait); first=False; continue
            left=[] if first else left[1:]
        return out
