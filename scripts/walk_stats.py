import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,numpy as np
D=json.load(open(paths.DATA+'walk688_events.json')); f=D['fps']; A={k:np.array(v) for k,v in D.items() if k[0] in 'LR'}
P=[np.diff(A[k]).mean() for k in A]; T=np.mean(P); print('stride period s: %.3f  (sd over single strides %.3f)'%(T/f,np.concatenate([np.diff(A[k]) for k in A]).std()/f))
for l in('LH','LF','RH'):
    s=[]
    for a in A[l+'_on']:
        o=A[l+'_off'][A[l+'_off']>a]
        if len(o): s.append(o[0]-a)
    print(l,'stance %.2f s duty %.2f +- %.2f'%(np.mean(s)/f,np.mean(s)/T,np.std(s)/T))
for l in('LF','RH'):
    ph=[((b-A['LH_on'][A['LH_on']<=b+.5][-1])/T) for b in A[l+'_on'] if (A['LH_on']<=b+.5).any()]; print(l,'phase after LH contact %.2f +- %.2f'%(np.mean(ph),np.std(ph)))
