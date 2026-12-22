import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,numpy as np
E=json.load(open(paths.DATA+'walk696_events.json')); T=np.mean(np.concatenate([np.diff(E[k][q]) for k in('LH','LF','RH','RF') for q in('down','up')])); sd=np.std(np.concatenate([np.diff(E[k][q]) for k in('LH','LF','RH','RF') for q in('down','up')]))
print('stride %.1f frames (sd %.1f)'%(T,sd)); L=np.array(E['LH']['down'])
for k in('LH','LF','RH','RF'):
    d=np.array(E[k]['down']); u=np.array(E[k]['up']); st=[min(u[u>x])-x for x in d if (u>x).any()]; ph=[((x-L[0])/T)%1 for x in d]; ph=[p-1 if p>.95 else p for p in ph]; print(k,'duty %.2f'%(np.mean(st)/T),np.round(np.array(st)/T,2),'touchdown phase %.2f'%np.mean(ph),np.round(ph,2))
# support pattern from the mean stance intervals
iv={'LH':(0,.79),'LF':(.21,.94),'RH':(.50,1.25),'RF':(.71,1.46)}; p=np.linspace(0,1,10000,endpoint=False); n=sum(((p>=a)&(p<b))|((p+1>=a)&(p+1<b)) for a,b in iv.values())
print('feet on the ground, share of the stride:',{int(i):round(float(np.mean(n==i)),2) for i in np.unique(n)})
