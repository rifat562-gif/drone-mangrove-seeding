"""How well do the leg costs predict the time of a single leg?  The 15 linear offsets of pricefit.py, inner legs of the optimised random flights of cornerdata.py (corner_<name>.pkl), units V/A.
eq8 = plain turn penalty with the plane of pricefit.json, form = price.py, tab = table fitted to the same flights (cornertab.py), first = the first form of the formula, fitted to single legs and dropped (see the supplement).   python priceerr.py -> priceerr.json"""
import json,pickle,numpy as np,cornertab as C,price
VA=5/3; R=json.load(open("pricefit.json")); PH=np.radians(np.arange(181.))
co=np.linalg.lstsq(np.c_[np.ones(15),[r["x"] for r in R],[r["y"] for r in R]],[r["price"] for r in R],rcond=None)[0]; assert max(abs(co-np.array([price.A0,-price.AK,price.AD])))<.006,co
for r in R:
    F=pickle.load(open("corner_%s.pkl"%r["name"],"rb")); d=[];a=[];b=[];y=[]
    for l,c,t in F: k=np.arange(1,len(l)-1); d.append(l[k]); a.append(c[k-1]); b.append(c[k]); y.append(t[k])
    d,a,b,y=(np.concatenate(z) for z in (d,a,b,y)); k,dl=r["x"],r["y"]; x=d/(25/3); a,b=np.radians(abs(a)),np.radians(abs(b)); Y=y/VA; L=price.long_leg(PH,k,dl); la,lb=np.interp(a,PH,L),np.interp(b,PH,L)
    def cost(p0,e,least): c=lambda ph,l:(lambda w:w*p0*ph/(np.pi/2)+(1-w)*l)(np.exp(-(x/np.maximum(ph,1e-3))**e)); return np.maximum(x+(c(a,la)+c(b,lb))/2,least*dl)
    eq8=x+price.plain(k,dl)/2*(a+b)/(np.pi/2); form=cost(price.plain(k,dl),4,1.); first=cost(.5*(1-k)+.75*dl,2,1.25); H,B,st=C.fit(F,5.,5.)
    r.update(k=k,dl=dl,legs=len(Y),mean=float(Y.mean()),eq8=float(abs(Y-eq8).mean()),form=float(abs(Y-form).mean()),first=float(abs(Y-first).mean()),tab=st["mae"]/VA); print({z:(round(v,3) if isinstance(v,float) else v) for z,v in r.items()},flush=True)
print("means over the 15 offsets",{k:round(float(np.mean([r[k] for r in R])),3) for k in ("eq8","form","first","tab")}); json.dump(dict(offsets=R),open("priceerr.json","w"),indent=1)
