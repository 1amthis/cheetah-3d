"""ear pose search in the web view: webears.py out.jpg key "tw,ro,pi|tw,ro,pi;..." px"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import cv2; from webheads import *; from skinm import skinm; import bodyshots as BS
def go(out,k,specs,px=420,box=None):
    J=[]
    for i,s in enumerate(specs):
        a=[tuple(float(x) for x in q.split(',')) for q in s.split('|')]
        if k in BS.SH.FT: j=BS.job(k,0,0,px,'we',box=box); p={**BS.SH.FT[k]['pose'],**ears(*a)}
        else: j=jobs([k],0,0,px,'we')[0]; p={**POSE.get(k,{}),**ears(*a)}
        j=dict(j); j.pop('pose',None); j['dpr']=2; j['skin']=skinm(p); j['out']=W+f'we_{i}.png'; J.append(j)
    web(J); wh=(J[0]['w'],J[0]['h']); ph=BS.photo(k,wh,box) if k in BS.SH.FT else photo(k,wh); R=[ph]
    for i in range(len(specs)): a=cv2.resize(cv2.imread(W+f'we_{i}.png',-1),wh,interpolation=cv2.INTER_AREA).astype(float); al=a[...,3:]/255; R.append((a[...,:3]*al+np.median(ph[:8].reshape(-1,3),0)*(1-al)).astype(np.uint8))
    n=4; R+=[R[0]*0]*((-len(R))%n); cv2.imwrite(out,np.concatenate([np.concatenate(R[i:i+n],1) for i in range(0,len(R),n)]),[1,92])
if __name__=='__main__': go(sys.argv[1],sys.argv[2],sys.argv[3].split(';'),int(sys.argv[4]) if len(sys.argv)>4 else 420,[int(x) for x in sys.argv[5].split(',')] if len(sys.argv)>5 else None)
