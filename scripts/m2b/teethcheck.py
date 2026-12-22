"""No tooth may be seen from outside with the jaw closed. From every tooth vertex 400 rays go out; a ray that leaves the head without meeting skin means the tooth shows.
teethcheck.py [jaw degrees]; exit code 1 on failure."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import bpy; from mathutils.bvhtree import BVHTree; from mathutils import Vector; from model import *
def check(jaw=0.):
    P=posed({'jaw':jaw}); X,Fp,mp=P['parts']; V=P['clay'][:NS]; F=F0[(F0<NS).all(1)]; U=[tuple(v) for v in V]; G=[tuple(int(i) for i in f) for f in F]
    for a,fa,_ in P['eyes']: G+=[tuple(int(i)+len(U) for i in f) for f in fa]; U+=[tuple(v) for v in a]                 # the eyeballs close the sockets
    B=BVHTree.FromPolygons(U,G); t=np.unique(Fp[np.asarray(mp)==3]); k=np.arange(400)+.5; ph=np.arccos(1-2*k/400); th=np.pi*(1+5**.5)*k; D_=np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1); bad=[]
    for i in t:
        o=Vector(X[i]); 
        if any(B.ray_cast(o,Vector(d),4.)[0] is None for d in D_): bad.append(i)
    return t,bad,X
if __name__=='__main__':
    t,bad,X=check(float(sys.argv[1]) if len(sys.argv)>1 else 0.); Q=Face.toh(X[bad]) if bad else np.zeros((0,3)); print('tooth vertices',len(t),'visible from outside',len(bad)); print(np.round(Q[:8],1)); sys.exit(bool(bad))
