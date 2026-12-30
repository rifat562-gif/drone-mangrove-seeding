import sys,time,numpy as np,experiments as E,multiprocessing as mp,contextlib,os
def hgs(a):
    import hygese as H; X,cap,sec,seed=a; Y=np.vstack([[0.,0.],X])*100; Y=Y-Y.min(0); D=np.hypot(*(Y[:,None]-Y[None]).transpose(2,0,1)); n=len(X)
    s=H.Solver(parameters=H.AlgorithmParameters(timeLimit=sec,seed=seed),verbose=False); r=s.solve_cvrp(dict(distance_matrix=D,num_vehicles=-(-n//cap),depot=0,demands=np.r_[0,np.ones(n)],vehicle_capacity=cap,service_times=np.zeros(n+1),x_coordinates=Y[:,0],y_coordinates=Y[:,1]),rounding=False); return r.cost/100,[[c-1 for c in z] for z in r.routes]
def go(a): c,s,k,t=a; d,R=hgs((E.field(s),c,t,k)); return c,s,k,t,round(d,1),len(R),max(map(len,R))
if __name__=="__main__":
    with mp.Pool(2) as p:
        for z in p.imap(go,[(c,s,k,t) for t in (10,30) for s in (0,1) for c in (30,100) for k in (1,2)]): print(z,flush=True)
