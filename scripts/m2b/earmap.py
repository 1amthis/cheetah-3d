"""Ear coordinates for the coat and the fur: distance to the rim in mm (0 elsewhere), angle round the opening, and how far the outside faces backwards."""
import numpy as np
from scipy.spatial import cKDTree
def earmap(V,F,TAG,N,Q):
    e=np.isin(TAG,['ear','earin']); rim=np.zeros(len(V),bool); isin=TAG=='earin'; isout=TAG=='ear'
    for k in range(4):
        a,b=F[:,k],F[:,(k+1)%4]; m=isout[a]&isin[b]; rim[a[m]]=True; m=isout[b]&isin[a]; rim[b[m]]=True
    dr=np.full(len(V),99.)
    for sg in(1,-1):
        s=rim&(V[:,1]*sg>0); m=e&(V[:,1]*sg>0); dr[m]=cKDTree(V[s]).query(V[m])[0]*1e3
    y=np.abs(Q[:,2]); ang=np.degrees(np.arctan2(Q[:,1]-112,y-102)); sg=np.where(V[:,1]<0,-1.,1.)      # 0 outwards, 90 up, 180 towards the crown
    back=-N[:,0]*.90+N[:,1]*sg*.22-N[:,2]*.10; return dr,ang,back,rim
