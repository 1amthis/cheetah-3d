"""Numbers straight from the digitised 2-D points of data/gallop697.json (no model involved)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,numpy as np
D=json.load(open(paths.DATA+'gallop697.json')); F=[k for k in D if k.isdigit()]; F.sort(key=lambda k:D[k]['phase'])
a=lambda p,q: np.degrees(np.arctan2(-(q[1]-p[1]),q[0]-p[0]))   # animal faces left; + = rises toward the tail
R=[]
for k in F:
    p={n:np.array(v[:2],float) for n,v in D[k]['pts'].items()}
    th=a(p['withers'],p['backmid']); pe=a(p['croup'],p['tail0']); lb=a(p['backmid'],p['croup']); hd=a(p['nose'],p['occ']); tl=a(p['tail0'],p['tail1']); L=np.linalg.norm(p['withers']-p['tail0'])
    R.append((D[k]['phase'],th,lb,pe,th-pe,hd,tl,L,(p['occ'][1]+p['nose'][1])/2-(p['withers'][1]+p['tail0'][1])/2)); print('ph %.2f f%s  thorax %6.1f  loin %6.1f  pelvis %6.1f | bend(thorax-pelvis) %6.1f | head pitch %5.1f | tail base %6.1f | withers-tailroot %4.0f px | head below mid-topline %5.0f px'%(R[-1][0],k,*R[-1][1:]))
R=np.array(R); print('bend range %.0f..%.0f = %.0f deg'%(R[:,4].min(),R[:,4].max(),np.ptp(R[:,4]))); print('head pitch sd %.1f range %.1f'%(R[:,5].std(),np.ptp(R[:,5]))); print('pelvis pitch range %.0f'%np.ptp(R[:,3])); print('withers-tail chord max/min %.2f'%(R[:,7].max()/R[:,7].min()))
C=D['contacts']
for s in('seq697','seq693'):
    c=C[s]; k=list(c); print(s,{q:'duty %.2f'%(c[q][1]-c[q][0]) for q in k},'gathered flight %.2f'%(c[k[2]][0]-c[k[1]][1]),'extended flight %.2f'%(1+c[k[0]][0]-c[k[3]][1]))
