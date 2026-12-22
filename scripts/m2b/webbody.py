"""webbody.py keys height [query] [tag] : web renders at the fitted body cameras -> work/<tag>_<key>.png (double size)"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from bodyshots import job; from webheads import web
def wjobs(ks,H,tag='wb'):
    J=[job(k,0,0,H,tag) for k in ks]
    for j in J: j['dpr']=2; j.pop('pose')
    return J
if __name__=='__main__': web(wjobs(sys.argv[1].split(','),int(sys.argv[2]),sys.argv[4] if len(sys.argv)>4 else 'wb'),sys.argv[3] if len(sys.argv)>3 else '')
