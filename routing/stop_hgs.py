"""Stop-and-drop planned with HGS-CVRP on rest-to-rest flight times (20 s, two seeds), the same solver that the new method uses for its routes. Also for the size test fields."""
import sys,json,numpy as np,experiments as E,multiprocessing as mp
def hgs_m(D,X,cap,sec,seed):
    import hygese as H; Y=np.vstack([[0.,0.],X])*100; Y=Y-Y.min(0); n=len(X); s=H.Solver(parameters=H.AlgorithmParameters(timeLimit=sec,seed=seed),verbose=False); r=s.solve_cvrp(dict(distance_matrix=D,num_vehicles=-(-n//cap),depot=0,demands=np.r_[0,np.ones(n)],vehicle_capacity=cap,service_times=np.zeros(n+1),x_coordinates=Y[:,0],y_coordinates=Y[:,1]),rounding=False); return r.cost,[[c-1 for c in z] for z in r.routes]
def rr(s,V=5.,a=3.): return np.where(s<V*V/a,2*np.sqrt(s/a),s/V+V/a)
def stop(X,cap,sec,seed,V=5.,a=3.):
    Y=np.vstack([[0.,0.],X]); T=rr(np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)),V,a); c,R=hgs_m(T*1000,X,cap,sec,seed); f=sum(T[0,z[0]+1]+T[z[-1]+1,0]+sum(T[i+1,j+1] for i,j in zip(z[:-1],z[1:])) for z in R); assert sorted(sum(R,[]))==list(range(len(X))) and max(map(len,R))<=cap; return float(f),len(R)      # flight time without the hover
def go(a): sd,cap,k=a; f,m=stop(E.field(sd),cap,20,k); return dict(seed=sd,cap=cap,k=m,f=f+1.8*300,run=k)
if __name__=="__main__":
    O={(r["cap"],r["seed"]):r["stop"]["f"] for r in map(json.loads,open("run80.jsonl")) if r["site"]=="Chakaria"}
    with mp.Pool(2) as p:
        for r in p.imap(go,[(s,c,k) for s in range(20) for c in (30,100) for k in (1,2)]): open("stop_hgs.jsonl","a").write(json.dumps(r)+"\n"); print(r,"old %.1f"%O[r["cap"],r["seed"]],flush=True)
