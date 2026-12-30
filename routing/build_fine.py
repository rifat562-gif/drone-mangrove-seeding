"""Fine lattice table: 5 speeds x 24 headings. Slow->fast legs follow by time reversal, mirrored bearings by symmetry."""
import numpy as np, time, leg_test as L
R=np.unique(np.concatenate([[0,.03,.06,.09,.12],np.arange(.18,1.5,.06),np.arange(1.56,3,.12),np.arange(3.2,5.1,.3),[5.6,6.5,8,10]])); PH=np.radians([0,1,2.5,5,8,12,17,23,30,37.5,45,52.5,60,67.5,75,82.5,90,97.5,105,115,125,135,150,165,180]); SP=[1.,.8,.6,.4,.2]; H=24
rr,pp=np.meshgrid(R,PH,indexing="ij"); P=np.stack([rr*np.cos(pp),rr*np.sin(pp)],-1).reshape(-1,2); m=len(P); mv=np.zeros((5,5,H,len(R),len(PH)),np.float32); rs=np.zeros((5,len(R),len(PH)),np.float32); t=time.time()
for b in range(5): rs[b]=L.legs(P,np.zeros((m,2)),np.tile([SP[b],0.],(m,1))).reshape(len(R),-1)
for a in range(5):
    for b in range(a,5):
        for k in range(H):
            e=2*np.pi*k/H; mv[a,b,k]=L.legs(P,np.tile([SP[a],0.],(m,1)),np.tile([SP[b]*np.cos(e),SP[b]*np.sin(e)],(m,1))).reshape(len(R),-1)
        print(a,b,round(time.time()-t),"s",flush=True)
np.savez("fine_table.npz",mv=mv,rs=rs,r=R,phi=PH,sp=SP); print("done",m,flush=True)
