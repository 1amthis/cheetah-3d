"""all clips by name, cached to data/clips/<name>.pkl"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from core import *; import pickle,os
D=paths.DATA+'clips/'; os.makedirs(D,exist_ok=True)
def build(name):
    if name in("walk","trot","stalk"): import gaits; return gaits.walk(dict(walk=gaits.WALK,trot=gaits.TROT,stalk=gaits.STALK)[name],fps=60)
    if name=='gallop': from gallop import gallop; return gallop()
    if name in('idle_walk','walk_idle','walk_trot','trot_walk','trot_gallop','gallop_trot','walk_stalk','stalk_walk','stalk_gallop'): import trans; return trans.build(name)
    import motions; return motions.build(name)
def get(name,fresh=False):
    p=D+name+'.pkl'
    if fresh or not os.path.exists(p): c=build(name); pickle.dump(c,open(p,'wb'))
    return pickle.load(open(p,'rb'))
if __name__=='__main__':
    import sys; from checks import check
    for n in sys.argv[1:]: check(get(n,True))
