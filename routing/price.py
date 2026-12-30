"""The time of a leg between two releases as a formula, without training.  Units: turning radius V^2/A for lengths, V/A for times;  k = kappa A/V, dl = delta A/V.
plain(k,dl)            price of a right angle on short legs.  It is the best price of a plain turn penalty, a plane fitted once to the flights of cornerdata.py for 15 linear offsets (pricefit.py)
long_leg(phi,k,dl)     extra time of a corner phi between two long legs at full speed: the vehicle turns by th before the release and by phi-th after it, th may be negative
corner(d,phi,k,dl)     price of a corner for a leg of length d: the plain price in proportion to the angle if the leg is shorter than the turning arc phi, the price of long legs if it is longer
leg(d,a,b,k,dl)        time of a leg minus d, with half the price of the corners a and b at its ends;  a leg contains a run-in, so it takes at least dl
table(kappa,delta,V,A) the same in seconds on the grid of cornertab.py, for the route search (corner.c);  eq8 = price of a right angle: a plain turn penalty for all legs instead"""
import numpy as np,cornertab as C
A0,AK,AD=.57,.50,.19
def plain(k,dl): return max(A0-AK*k+AD*dl,0.)
def long_leg(phi,k,dl):
    phi=np.asarray(np.abs(phi),float); th=np.radians(np.arange(-90,180.5,.5)); f=phi[...,None]-th
    c=(k+dl)*(1-np.cos(th))+abs(th)-np.sin(abs(th))-k*(1-np.cos(f))+abs(f)-np.sin(abs(f)); return np.where(f>=-1e-9,c,9.).min(-1)
def corner(d,phi,k,dl): phi=np.abs(phi); w=np.exp(-(d/np.maximum(phi,1e-3))**4); return w*plain(k,dl)*phi/(np.pi/2)+(1-w)*long_leg(phi,k,dl)
def leg(d,a,b,k,dl): return np.maximum((corner(d,a,k,dl)+corner(d,b,k,dl))/2,dl-d)
def table(kappa,delta,V=5.,A=3.,eq8=None):
    k,dl,T=kappa*A/V,delta*A/V,5/3; D=2*np.expm1(np.arange(C.ND)/C.SC)/(25/3); a=np.radians(np.arange(C.NA)*15.); b=np.radians(np.abs(np.arange(C.NB)-12)*15.)          # the grid is in the metres and seconds of a vehicle with 5 m/s and 3 m/s^2
    if eq8 is not None: w=eq8/np.pi; H=np.broadcast_to(w*(a[:,None]+b[None]),(C.ND,C.NA,C.NB)); B=np.broadcast_to(w*a,(C.ND,C.NA))
    else: H=leg(D[:,None,None],a[None,:,None],b[None,None,:],k,dl); B=corner(D[:,None],a[None],k,dl)/2
    return (H*T).astype(np.float32).copy(),(B*T).astype(np.float32).copy()
