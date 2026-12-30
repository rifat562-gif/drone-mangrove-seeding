"""The price of a right angle, fitted for several slopes kappa of the offset and run-ins delta (only flight time counts), and a formula for it.  Units: V/A.   python pricefit.py"""
import sys,json,numpy as np,turntab as T
VA=5/3; N=[("lin0",0,.6),("lin0.333333",1/3,.6),("lin0.666667",2/3,.6),("lin1",1,.6),("lin1.66667",5/3,.6),("k1.33333d0.6",4/3,.6),("k2d0.6",2,.6),("k0d0",0,0),("k0.333333d0",1/3,0),("k0.666667d0",2/3,0),("k1d0",1,0),("k1.66667d0",5/3,0),("k0d1.2",0,1.2),("k0.666667d1.2",2/3,1.2),("k1.33333d1.2",4/3,1.2)]
R=[]
for nm,k,d in N:
    (a,b),e,(a0,b0),e0=T.fit(nm); R.append(dict(name=nm,x=k/VA,y=d/VA,price=180*b/VA,straight=a/VA,mae=e/VA,first=90*b0/VA)); print("%-14s kappa A/V %.2f  delta A/V %.2f  price of a right angle %.3f  mean error of a leg %.3f  (first and last leg %.3f)"%(nm,k/VA,d/VA,180*b/VA,e/VA,90*b0/VA))
x=np.array([r["x"] for r in R]); y=np.array([r["y"] for r in R]); p=np.array([r["price"] for r in R])
def show(nm,M):
    c=np.linalg.lstsq(M,p,rcond=None)[0]; e=p-M@c; print(nm,"coefficients",np.round(c,3),"largest error %.3f, mean %.3f"%(abs(e).max(),abs(e).mean())); return c
o=np.ones_like(x); show("a + b k + c d",np.c_[o,x,y]); show("a + b (k+d)",np.c_[o,x+y]); show("a + b k + c d + e k d",np.c_[o,x,y,x*y]); show("a + b k + c d + e k^2",np.c_[o,x,y,x*x]); m=abs(y-.36)<.01; c=np.linalg.lstsq(np.c_[o,x][m],p[m],rcond=None)[0]; print("run-in of 0.36 only:",np.round(c,3),np.round(p[m]-np.c_[o,x][m]@c,3))
json.dump(R,open("pricefit.json","w"),indent=1)
