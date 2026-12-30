"""Numerical check of the proposition on the shortest order: the explicit flight of the proof is flown step by step (limits, release points, time), and the lower bound is compared with optimised flights."""
import numpy as np,json,glob,pickle
rng=np.random.default_rng(3); worst=dict(a=0,v=0,serve=0,t=-9,end=0)
def fly(P,V,A,ka,de,dt=2e-4):
    k=ka+de; w=min(V,k*A/2); z=np.zeros(2); v=np.zeros(2); T=0.; am=vm=mis=0.
    def adv(qd,t):
        """q moves with constant velocity qd for t seconds: exact solution of k v' = qd - v"""
        nonlocal z,v,T,am,vm
        e=np.exp(-t/k); am=max(am,np.hypot(*(qd-v))/k); v1=qd+(v-qd)*e; z=z+qd*t+(v-qd)*k*(1-e); v=v1; T+=t; vm=max(vm,np.hypot(*v))
    for x in P:
        q=z+k*v; d=x-q; L=np.hypot(*d); 
        if L>0: adv(d/L*w,L/w)
        mis=max(mis,np.hypot(*(z+k*v-x))); u=v.copy(); z=z+u*de; T+=de; mis=max(mis,np.hypot(*(z+ka*u-x)))      # run-in, release at x - ka u
    q=z+k*v; L=np.hypot(*q)
    if L>0: adv(-q/L*w,L/w)
    s=np.hypot(*v)
    if s>0: assert k*s>=s*s/(2*A)-1e-9; T+=(k*s-s*s/(2*A))/s+s/A; end=np.hypot(*(z+k*v)); 
    else: end=np.hypot(*z)
    D=np.hypot(*np.diff(np.vstack([[0,0],P,[0,0]]),axis=0).T).sum(); ub=D/w+2*len(P)*de+1.25*k; return T,ub,am/A,vm/V,mis,end,(D+len(P)*k*A*de)/(V+k*A)
R=[]
for i in range(4000):
    n=int(rng.integers(1,60)); P=rng.uniform(-1,1,(n,2))*10**rng.uniform(-1,2.5)+rng.uniform(-50,50,2); V=10**rng.uniform(-.3,1.3); A=10**rng.uniform(-.5,1.3); ka=rng.choice([0.,10**rng.uniform(-2,1)]); de=10**rng.uniform(-2,.5); T,ub,am,vm,mis,end,lb=fly(P,V,A,ka,de); R.append((T-ub,am,vm,mis,end,lb-T))
R=np.array(R); print("time minus bound: max %.2e; largest |a|/A %.6f; largest |v|/V %.6f; largest miss %.1e m; end error %.1e m; lower bound minus time: max %.2e"%tuple(R.max(0)))
# lower bound and guarantee against optimised plans (linear offsets, only flight time)
o=[]
for l in open("rule2.jsonl"):
    r=json.loads(l); k=r["kappa"]+.6; a=k*3/5; rho=max(1+a,2+2/a); n=300; lb=(r["S_len"][0]+n*k*3*.6)/(5+k*3); ub=r["S_len"][0]/min(5,k*1.5)+2*n*.6+1.25*k*3; o.append((r["d"],round(r["kappa"],2),round(lb,1),round(min(r["S"],r["C"]),1),round(ub,1),round(rho,2),round(r["S"]/r["C"],3)))
print("d, kappa, lower bound, best plan, upper bound of the proof, rho, S/C"); [print(x) for x in o]
