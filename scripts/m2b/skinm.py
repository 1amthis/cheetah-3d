"""bone matrices of a pose for the web test page: skinm(pose) -> {M:{bone:16 numbers}, ks:{corrective:weight}}"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from rig import *
_R=None
def skinm(p):
    global _R
    if _R is None: _R=Rig()
    M=fk(p); e=expand(p); return dict(M={b:np.asarray(M[IX[b]]).ravel().round(6).tolist() for b in ORDER},ks={k.replace(':','_'):round(float(activation(k,e)),5) for k in _R.cor[0]})
