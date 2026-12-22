"""webheads.py keys px [query] : web renders at the head cameras -> work/wh_<key>.png"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,subprocess; from headshots import *
def web(J,q=''):
    import os; p=W+f'web_{os.getpid()}.json'; json.dump(J,open(p,'w'),default=float); r=subprocess.run(['node',paths.SCRIPTS+'m2b/webshot.mjs',p]+([q] if q else []),capture_output=True,text=True); print(r.stdout[-3500:],r.stderr[-1500:]); return r.stdout
if __name__=='__main__':
    keys=sys.argv[1].split(','); px=int(sys.argv[2]); J=jobs(keys,0,0,px,'wh')
    for k,j in zip(keys,J): j['poseName']='head_'+k if k in POSE else 'rest'; j['dpr']=2
    web(J,sys.argv[3] if len(sys.argv)>3 else '')
