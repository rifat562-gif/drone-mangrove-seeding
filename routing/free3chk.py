"""safety test: every leg of the real fine-tuned plans must cost at least the certified value of its boxes"""
import pickle,numpy as np,free3 as F,polish as P,experiments as E
F.load(); tot=0
for site in E.SITES:
    for cap in (30,100):
        lm=12.5 if cap==30 else 6.4; ft=F.FT[site]; add=F.adds(ft,lm); p0=float(P.p_of(ft,(0.,0.))); S=[];real=[]; ba=[]
        for sd in range(4):
            for (k,_),q in pickle.load(open("rtip_%s_%d_%d.pkl"%(site[:4],cap,sd),"rb")).items():
                if k!="pol": continue
                U=np.array(q["U"])/5; X=np.array(q["targets"])/F.L; sp=np.hypot(*U.T); b=np.minimum((sp*10).astype(int),9); an=np.arctan2(U[:,1],U[:,0]); c=np.array([np.where(F.PS==z)[0][0]+int(np.round(w/(2*np.pi/F.NH[z])))%F.NH[z] for z,w in zip(b,an)])
                R=X-F.offn(ft,F.UV[c]); A=R-.36*F.UV[c]; pen=np.array([.6+lm*(p0-float(P.p_of(ft,5*u))) for u in U])
                for i in range(1,len(U)): S.append((F.PS[c[i-1]],F.PS[c[i]],F.PH[c[i-1]],F.PH[c[i]],*(A[i]-R[i-1]),add[c[i]])); real.append(q["leg"][i]+pen[i])
                for i,out in ((0,True),(len(U)-1,False)):
                    Ra=X[i:i+1,None]-F.offn(ft,F.UV); st,en=F.base(Ra,Ra-.36*F.UV,add); ba.append((q["leg"][0]+pen[0]-st[0,c[0]]) if out else q["leg"][-1]-en[0,c[-1]])
        S=np.array(S); o=np.zeros(len(S)); I=lambda k: np.ascontiguousarray(S[:,k],np.int32); F.G.legs(len(S),I(0),I(1),I(2),I(3),np.ascontiguousarray(S[:,4:6]),o); v=o*F.Tu+S[:,6]; real=np.array(real)
        print(site,cap,len(S),"legs, violations",int((v>real).sum()),"closest %.4f"%(real-v).min(),"mean loss %.3f s/leg -> %.0f s per job"%((real-v).mean(),(real-v).sum()/4),"| base legs",len(ba),"violations",int((np.array(ba)<0).sum()),"loss %.1f per job"%(sum(ba)/4),flush=True)
