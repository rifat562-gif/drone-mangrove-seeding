"""Second check of Proposition 6 (written without the first one, proofcheck.py): the algebra with sympy, the flight of the proof by step-by-step integration, and the lower bound on the flights that were optimised for the 120 cases."""
import sympy as sp,numpy as np,json
V,A,k,d,N,K,T,D0,s=sp.symbols('V A k d N K T D0 s',positive=True)            # k = kappa + delta
w=sp.symbols('w',positive=True); D=(V+k*A)*(T-N*d)+V*N*d
assert sp.simplify(D-((V+k*A)*T-k*A*N*d))==0                                                                    # step 4
up=lambda D_: D_/w+2*N*d+sp.Rational(5,4)*k*K
assert sp.simplify(up(D)-((V+k*A)/w*T-N*d*(k*A/w-2)+sp.Rational(5,4)*k*K))==0                                   # step 5
assert sp.simplify((V+k*A)/V-(1+k*A/V))==0 and sp.simplify((V+k*A)/(k*A/2)-(2+2*V/(k*A)))==0                    # rho
stop=sp.simplify((k*s-s**2/(2*A))/s+s/A); assert sp.simplify(stop-(k+s/(2*A)))==0 and sp.simplify(stop.subs(s,k*A/2)-sp.Rational(5,4)*k)==0      # step 3: time to the base, and its value for the largest speed
print('algebra ok')
rng=np.random.default_rng(11); worst=dict(speed=0,acc=0,miss=0,time=-9,end=0,rest=0)
for c in range(400):
    n=int(rng.integers(1,13)); V_=10**rng.uniform(0,1.2); A_=10**rng.uniform(-.3,1.2); ka=rng.choice([0.,10**rng.uniform(-1.5,.7)]); de=10**rng.uniform(-1.5,.3); kk=ka+de; w_=min(V_,kk*A_/2); u_=w_*kk; P=(rng.uniform(-1,1,(n,2))*10**rng.uniform(-1.,.9)+rng.uniform(-3,3,2))*u_          # distances between a tenth and about ten times w k
    z=np.zeros(2); v=np.zeros(2); t=0.; dt0=kk/60; D=0.; q0=np.zeros(2)
    for p in list(P)+[np.zeros(2)]:
        D+=np.hypot(*(p-q0)); q0=p; q=z+kk*v; L=np.hypot(*(p-q)); m=max(1,int(np.ceil(L/w_/dt0))); h=L/w_/m; dq=(p-q)/L*w_ if L>0 else np.zeros(2)
        for _ in range(m):          # fourth-order Runge-Kutta for z' = v, v' = (q' - v)/k
            f=lambda v_: (dq-v_)/kk; k1=f(v); k2=f(v+h/2*k1); k3=f(v+h/2*k2); k4=f(v+h*k3); z=z+h*(v+h/6*(k1+k2+k3)); v=v+h/6*(k1+2*k2+2*k3+k4); worst['speed']=max(worst['speed'],np.hypot(*v)/V_); worst['acc']=max(worst['acc'],np.hypot(*k1)/A_); t+=h
        if p is q0 and not p.any() and L>=0 and np.array_equal(p,np.zeros(2)): break
        worst['miss']=max(worst['miss'],np.hypot(*(z+kk*v-p))); u=v.copy(); z=z+de*u; t+=de; worst['miss']=max(worst['miss'],np.hypot(*(z+ka*u-p)))          # run-in, then release at p - ka u
    sp_=np.hypot(*v); worst['end']=max(worst['end'],np.hypot(*(z+kk*v)))
    if sp_>0:
        a=sp_**2/(2*A_); assert a<=kk*sp_; x=z+v*(kk*sp_-a)/sp_; t+=(kk*sp_-a)/sp_; x=x+v/sp_*a; t+=sp_/A_; worst['rest']=max(worst['rest'],np.hypot(*x))
    worst['time']=max(worst['time'],t-(D/w_+2*n*de+1.25*kk))
print('flight of the proof, 400 random cases, step-by-step: speed/V max %.6f, acceleration/A max %.6f, miss %.1e m, look-ahead point at the base %.1e m, stop %.1e m, time minus bound max %.2e s'%tuple(worst[x] for x in ('speed','acc','miss','end','rest','time')))
b=[];r_=[]
for l in open('rule5.jsonl'):
    r=json.loads(l); kk=r['kappa']+r['run']
    if kk<=0: continue
    for T_,L_ in ((r['F'],r['F_len'][0]),(r['S'],r['S_len'][0])): b.append(L_/((5+3*kk)*T_-3*kk*300*r['run']))
    x=3*kk/5; rho=max(1+x,2+2/x); r_.append(r['S']/(rho*r['F']+1.25*kk*3))
print('step 4 on',len(b),'optimised plans: path length / largest possible length, max %.3f'%max(b),'| shortest order against rho x method + 5/4 k K, max %.3f'%max(r_))
