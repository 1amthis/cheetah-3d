"""Openness (1 = open, 0 = closed in) of every rest vertex towards its own neighbourhood of 12 cm -> data/ao2b.npz. Used only by the web version."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import time; import numpy as np
from rig import *; import bpy; from mathutils.bvhtree import BVHTree; from mathutils import Vector
t0=time.time(); X=V0.copy(); T=BVHTree.FromPolygons(X.tolist(),F.tolist()); nn=np.zeros_like(X); a=np.cross(X[F[:,2]]-X[F[:,0]],X[F[:,3]]-X[F[:,1]]); [np.add.at(nn,F[:,i],a) for i in range(4)]; nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-12
n=40; i=np.arange(n)+.5; r=np.sqrt(i/n); ph=np.pi*(1+5**.5)*i; H=np.stack([r*np.cos(ph),r*np.sin(ph),np.sqrt(1-r*r)],1); ao=np.zeros(len(X)); M=.12
for k in range(len(X)):
    z=nn[k]; x=np.cross(z,[0,0,1.] if abs(z[2])<.9 else [1.,0,0]); x/=np.linalg.norm(x); y=np.cross(z,x); D_=H@np.stack([x,y,z]); o=Vector(X[k]+z*.0015); s=0
    for d in D_.tolist():
        h=T.ray_cast(o,Vector(d),M)[3]; s+=1. if h is None else (h/M)**1.0
    ao[k]=s/n
np.savez(paths.DATA+'ao2b.npz',ao=ao); print('ao',np.percentile(ao,[1,5,25,50,90]).round(2),time.time()-t0)
