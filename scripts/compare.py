"""Fit the blockout to digitised photo joints, render with the same view, and lay it next to the photo."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,sys,subprocess,numpy as np
from PIL import Image
from blockout import build,J
from posefit import solve
W=paths.WORK
specs=json.load(open(sys.argv[1])); names=sys.argv[2:] or list(specs); jobs=[]
for n in names:
    sp=specs[n]
    if n.startswith('_'): continue
    f=sp.get('face',1); pose,M,jt=solve(sp); k=sp['k']
    # translation from all digitised joint starts
    A=[];B=[]
    for b,(p,q) in sp['seg'].items():
        if b in('head','pelvis','lumbar','mid','thorax','neck1') or b[:4]=='tail': continue
        A.append([jt[b][0],jt[b][2]]); B.append([p[0]*f*k,-p[1]*k])
    t=np.mean(np.array(A)-np.array(B),0); V,T,_=build(pose,.005); np.savez(W+f'fit_{n}.npz',V=V,T=T)
    im=Image.open(paths.photo(sp['photo'])); w,h=im.size; cx=w/2*f*k+t[0]; cz=-h/2*k+t[1]; gz=-sp['ground']*k+t[1]
    y=-8*f; jobs.append(dict(npz=W+f'fit_{n}.npz',out=W+f'fit_{n}.png',w=w,h=h,ground=gz,samples=12,cam=dict(loc=[cx,y,cz],target=[cx,0,cz],ortho=max(w,h)*k)))
json.dump(jobs,open(W+'fit_jobs.json','w')); r=subprocess.run([sys.executable,paths.SCRIPTS+'render_clay.py',W+'fit_jobs.json'],capture_output=True,text=True)
if r.returncode: print(r.stderr[-1500:])
for n in names:
    if n.startswith('_'): continue
    a=Image.open(paths.photo(specs[n]['photo'])).convert('RGB'); b=Image.open(W+f'fit_{n}.png').convert('RGB'); o=Image.blend(a,b,.5); c=specs[n].get('crop',[0,0,*a.size]); S=[x.crop(c) for x in(a,b,o)]
    H=360; S=[x.resize((int(x.width*H/x.height),H)) for x in S]; O=Image.new('RGB',(sum(x.width for x in S)+8,H)); x0=0
    for x in S: O.paste(x,(x0,0)); x0+=x.width+4
    O.save(W+f'cmp_{n}.png'); print(n,O.size)
