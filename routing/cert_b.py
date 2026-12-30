import ctypes as ct, numpy as np, leg_test as L
G=ct.CDLL("./libcertb.so"); d=np.ctypeslib.ndpointer(np.float64,flags="C"); f=np.ctypeslib.ndpointer(np.float32,flags="C")
G.certs.argtypes=[ct.c_int,d,d,ct.c_double,ct.c_double,d]; G.table.argtypes=[ct.c_int,d,ct.c_int,ct.c_double,ct.c_double,ct.c_double,f]
H=24; W=np.pi/H; KR,KS=.55,.91
def cell(b0,h0,b1,h1,c0,c1,eps,kr=KR,ks=KS):
    """b=(lo,hi) speed band, h heading index, c = nominal speed (the pose the displacement is measured from)"""
    a0,a1=2*np.pi*h0/H,2*np.pi*h1/H; e0,e1=[np.cos(a0),np.sin(a0)],[np.cos(a1),np.sin(a1)]
    return [b0[0]*np.cos(W)-1e-6,b0[1]+1e-6,b0[1]*np.sin(W)+1e-6,b1[0]*np.cos(W)-1e-6,b1[1]+1e-6,b1[1]*np.sin(W)+1e-6,*e0,*e1,c0*e0[0],c0*e0[1],c1*e1[0],c1*e1[1],kr,ks,eps]
def certs(P,C,cap=9.,res=.01): P=np.ascontiguousarray(P,float); c=np.ascontiguousarray(C,float); o=np.zeros(len(P)); G.certs(len(P),P,c,cap,res,o); return o
def table(C,n,w,cap,res): c=np.ascontiguousarray(C,float); o=np.empty((len(c),n,n),np.float32); G.table(len(c),c,n,w,cap,res,o); return o
