"""Same window problem as wnlp, written as a staged control problem for the FATROP solver."""
import casadi as ca,numpy as np,wnlp as W
N,A,V=W.N,W.A,W.V; _c={}; RUN=.6
def build(m,ft,opts={}):
    ex,co,pc=ft[0],ft[1],ft[2]; X=ca.SX.sym("X",2,m); l=ca.SX.sym("l",4); r=ca.SX.sym("r",4); lam=ca.SX.sym("lam")
    def off(u): b=[u[0]**i*u[1]**j for i,j in ex]; return ca.vertcat(sum(co[k,0]*b[k] for k in range(len(ex))),sum(co[k,1]*b[k] for k in range(len(ex))))
    z=[];g=[];lo=[];hi=[];eq=[];nx=[];nu=[];ng=[];J=0; K=(m+1)*N+m; kinds=[]
    for k in range(m+1): kinds+=["s"]*N+(["d"] if k<m else [])
    xs=[ca.SX.sym("x%d"%i,5) for i in range(K+1)]; us=[ca.SX.sym("u%d"%i,2 if kinds[i]=="s" else 1) for i in range(K)]; leg=0
    for i in range(K):
        x,u=xs[i],us[i]; p,v,T=x[:2],x[2:4],x[4]; z+=[x,u]; nx.append(5); nu.append(u.shape[0]); c=[];cl=[];ch=[];ce=[]
        if kinds[i]=="s": h=T/N; f=ca.vertcat(p+h*v+.5*h*h*u,v+h*u,T); c+=[u[0]**2+u[1]**2]; cl+=[-np.inf]; ch+=[A*A]; ce+=[False]; J=J+T/N
        else:
            f=ca.vertcat(p+RUN*v,v,u[0]); t=p-(X[:,leg]-off(v)-RUN*v); c+=[t[0],t[1]]; cl+=[0,0]; ch+=[0,0]; ce+=[True,True]; s2=v[0]**2+v[1]**2; J=J+RUN+lam*(-pc[1]*s2-pc[2]*s2*s2); leg+=1
        if i==0: c+=[p[0]-l[0],p[1]-l[1],v[0]-l[2],v[1]-l[3]]; cl+=[0]*4; ch+=[0]*4; ce+=[True]*4
        else: c+=[v[0]**2+v[1]**2]; cl+=[-np.inf]; ch+=[V*V]; ce+=[False]
        c+=[T]; cl+=[.02]; ch+=[np.inf]; ce+=[False]
        g+=[xs[i+1]-f]; lo+=[0]*5; hi+=[0]*5; eq+=[True]*5; g+=c; lo+=cl; hi+=ch; eq+=ce; ng.append(len(c))
    x=xs[K]; z+=[x]; nx.append(5); nu.append(0); c=[x[0]-r[0],x[1]-r[1],x[2]-r[2],x[3]-r[3]]; g+=c; lo+=[0]*4; hi+=[0]*4; eq+=[True]*4; ng.append(4)
    o=dict(print_time=False,structure_detection="manual",nx=nx,nu=nu,ng=ng,N=K,equality=eq,fatrop=dict(print_level=0,max_iter=80,tol=1e-4,mu_init=1e-1)|opts,expand=True)
    S=ca.nlpsol("f%d"%m,"fatrop",dict(x=ca.vertcat(*z),f=J,g=ca.vertcat(*g),p=ca.vertcat(ca.vec(X),l,r,lam)),o); return S,np.array(lo,float),np.array(hi,float),kinds
def solve(X,l,r,U0,ft,lam,offv,opts={},slow=False):
    m=len(X); key=(m,id(ft),str(opts),RUN)
    if key not in _c: _c[key]=build(m,ft,opts)
    S,lo,hi,kinds=_c[key]; R=X-offv(U0); pts=[(l[0],l[1])]+list(zip(R,U0)); z=[]
    for k in range(m+1):
        pe,ve=(r[0],r[1]) if k==m else (R[k]-RUN*U0[k],U0[k]); t,a=(W.guess if slow else W.qguess)(pe-pts[k][0],pts[k][1],ve); h=t/N; p,v=np.array(pts[k][0],float),np.array(pts[k][1],float)
        for s in range(N): z+=[p[0],p[1],v[0],v[1],t,a[s,0],a[s,1]]; p=p+h*v+.5*h*h*a[s]; v=v+h*a[s]
        if k<m: z+=[pe[0],pe[1],ve[0],ve[1],t,0.]; tz=len(z)-1
        if k>0: z[tl]=t
        if k<m: tl=tz
    z+=[r[0][0],r[0][1],r[1][0],r[1][1],t]
    s=S(x0=z,p=np.concatenate([X.ravel(),l[0],l[1],r[0],r[1],[lam]]),lbg=lo,ubg=hi); g=np.array(s["g"]).ravel(); vio=max((lo-g).max(),(g-hi).max()); x=np.array(s["x"]).ravel(); T=np.zeros(m+1); Ac=np.zeros((m+1,N,2)); U=np.zeros((m,2)); c=0
    for k in range(m+1):
        q=x[c:c+7*N].reshape(N,7); T[k]=q[0,4]; Ac[k]=q[:,5:]; c+=7*N
        if k<m: U[k]=x[c+2:c+4]; c+=6
    return (float(s["f"]) if vio<1e-3 else 1e9),U,T,vio,Ac
