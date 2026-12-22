"""Fit the skeleton to digitised video frames (side-on). One shared scale per clip, per-frame pose; writes poses, an overlay sheet and an angle table.
fit_gallop.py data.json seqdir frames(comma) outprefix [--mirror side]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,subprocess,numpy as np
import fit3d as F
from PIL import Image
F.PT.update({'backmid':('mid',(570,209),0),'lumtop':('lumbar',(645,196),0),'chestbot':('thorax',(482,356),0),'waist':('lumbar',(655,293),0)})
for k in F.SIG:
    if k.startswith(('yaw','roll')): F.SIG[k]=1.5
    elif k in('lumbar','mid'): F.SIG[k]=20
    elif k=='thorax': F.SIG[k]=14
    elif k=='pelvis': F.SIG[k]=30
    elif k.startswith('tail'): F.SIG[k]=60
    elif k.startswith('scap'): F.SIG[k]=28
    elif k in('neck1','neck2','head'): F.SIG[k]=25
    else: F.SIG[k]=65
F.SV=np.array([F.SIG[k] for k in F.KEYS],float)
D=json.load(open(sys.argv[1])); d=sys.argv[2]; fr=sys.argv[3].split(','); pre=sys.argv[4]; az=float(sys.argv[5]) if len(sys.argv)>5 else 90; sc0=float(sys.argv[6]) if len(sys.argv)>6 else 700
def spec(f,sc,tight): 
    im=Image.open(f'{d}/{int(f):08d}.jpg'); return dict(photo=f'{d}/{int(f):08d}.jpg',w=im.width,h=im.height,az=az,el=0,azs=3,scale=sc,dist=60,ros=.8,pts=D[f]['pts'],px_sigma=D.get('_px',8))
r=[F.fit(spec(f,sc0,0)) for f in fr]; sc=np.exp(np.median([q[1][2] for q in r])); print('median scale px/m %.0f'%sc,[round(float(np.exp(q[1][2]))) for q in r])
_l=F.least_squares
def ls(res,x0,**k):  # hold the scale at the clip median
    return _l(lambda x: np.r_[res(x),(x[2]-np.log(sc))/.01],x0,**k)
F.least_squares=ls
J=[];R={}
for f in fr:
    sp=spec(f,sc,1); pose,c,e,M=F.fit(sp); R[f]=dict(phase=D[f].get('phase'),pose=pose,cam=c.tolist(),err=e); print(f,'mean err px %.1f (%.0f mm)'%(np.mean(list(e.values())),np.mean(list(e.values()))/sc*1000),'worst',sorted(e.items(),key=lambda t:-t[1])[:3]); sp['noground']=True; J.append(F.jobs(pre+f,sp,pose,c,M))
json.dump(R,open(F.W+pre+'result.json','w'),default=float,indent=1); json.dump(J,open(F.W+'f3_jobs.json','w'))
r=subprocess.run([sys.executable,paths.SCRIPTS+'render_clay.py',F.W+'f3_jobs.json'],capture_output=True,text=True); print(r.stderr[-800:] if r.returncode else 'rendered')
