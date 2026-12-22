"""joint angles, world pitches and joint heights of the poses fitted to photos. poseinfo.py n618 n116 ..."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from core import *; import json
FIT=json.load(open(paths.DATA+'fits2.json'))
def world(p): M_=fk(p); return {b:M_[IX[b]] for b in IX}
def leginfo(p,M=None):
    """toe pivots, metapodium and paw world pitch per leg"""
    M=M or world(p); return {k+s:dict(toe=np.mean([(M[f'{n}{t}{s}']@np.r_[B[f'{n}{t}{s}'][1],1])[:3] for t in range(4)],0),meta=pit(M[m+s][:3,:3]),paw=pit(M[w+s][:3,:3])) for k,n,m,w in(('f','ftoe','carp','fpaw'),('h','htoe','meta','hpaw')) for s in 'LR'}
def show(k,p):
    M=world(p); h=lambda b:(M[b]@np.r_[B[b][1],1])[2]; print(k,{b:round(p.get(b,0)) for b in('pelvis','lumbar','mid','chest','neck1','neckb','head','tl0','tl1','tl2','tl3','tl4','roll_pelvis','yaw_pelvis','belly')},'dz',round(p.get('dz',0),3),'hip %.3f blade %.3f head %.3f'%(h('femL'),h('scapL'),h('head')),'thorax pitch %.0f head pitch %.0f'%(pit(M['thorax'][:3,:3]),pit(M['head'][:3,:3])))
    I=leginfo(p,M)
    for s in 'LR': print('  ',s,{b:round(p.get(b+s,0)) for b in('scap','arm','fore','carp','fpaw','roll_arm','fem','tib','meta','hpaw','roll_fem')},'fore meta %.0f paw %.0f toe %s'%(I['f'+s]['meta'],I['f'+s]['paw'],I['f'+s]['toe'].round(2).tolist()),'hind meta %.0f paw %.0f toe %s'%(I['h'+s]['meta'],I['h'+s]['paw'],I['h'+s]['toe'].round(2).tolist()),'elbow %.2f carpus %.2f stifle %.2f hock %.2f'%(h('fore'+s),h('carp'+s),h('tib'+s),h('meta'+s)))
if __name__=='__main__':
    for k in sys.argv[1:]: show(k,FIT[k]['pose'])
    print('rest hip',B['femL'][1].round(3),'blade',B['scapL'][1].round(3),'head',B['head'][1].round(3),'toes',TP['ftoeL'].round(3),TP['htoeL'].round(3))
