"""Turn joint landmarks digitised on a photo into bone rotations for the blockout (sagittal view).
Input json: {"face": 1|-1 (animal faces +x / -x in the image), "scale": m per px or null, "chains": {...}}
Each chain lists image points; segment directions are matched, bone lengths stay the model's own."""
import numpy as np, json, sys
from blockout import J,P,fk,ORDER,joints
SEG={ # bone: (rest start px, rest end px)
 'pelvis':((760,235),(690,215)),'lumbar':((690,215),(622,228)),'mid':((622,228),(550,238)),'thorax':((550,238),(437,235)),
 'neck1':((405,238),(368,200)),'neck2':((368,200),(338,168)),'head':((335,163),(262,176)),
 'tail0':((790,226),(818,310)),'tail1':((818,310),(838,385)),'tail2':((838,385),(880,430)),'tail3':((880,430),(925,444)),'tail4':((925,444),(974,440))}
LIMB={'scap':((437,215),(376,275)),'arm':((376,275),(437,363)),'fore':((437,363),(432,498)),'carp':((432,498),(424,548)),'fpaw':((424,550),(393,560)),
 'fem':((758,248),(686,366)),'tib':((686,366),(737,474)),'meta':((737,474),(694,546)),'hpaw':((694,548),(643,558))}
for k,v in LIMB.items():
    for s in 'LR': SEG[k+s]=v
def ang(a,b): d=b-a; return np.degrees(np.arctan2(d[1],d[0]))
def solve(spec):
    """spec['seg'][bone]=[[x0,y0],[x1,y1]] in image px (y down). returns pose dict"""
    f=spec.get('face',1); ab={}
    for b,(p,q) in spec['seg'].items():
        p=np.array([p[0]*f,-p[1]],float); q=np.array([q[0]*f,-q[1]],float); ab[b]=ang(p,q)
    pose=dict(spec.get('extra',{})); acc={}
    for b in ORDER:
        par=J[b][0]; base=acc.get(par,0.0)
        if b in ab: r0=ang(P(*SEG[b][0]),P(*SEG[b][1])); w=(ab[b]-r0+180)%360-180; pose[b]=((w-base+180)%360-180); acc[b]=w
        else: acc[b]=base+pose.get(b,0)
    M=fk(pose); jt=joints(M); return pose,M,jt
def ground(pose,feet):
    """shift so that the lowest of the listed paws touches z=0 at its rest clearance"""
    M=fk(pose); jt=joints(M); rest=joints(fk({})); dz=min(jt[k][2]-rest[k][2] for k in feet); pose['dz']=pose.get('dz',0)-dz; return pose
