"""t2b.py out view[,view] [hair] [samples] : quick 2B looks"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,subprocess; import views as V, numpy as np
from shape import hp
def job(v,out,hair=0,samples=32,scale=1.,**kw):
    d,t,o,w,h=V.VIEWS[v] if isinstance(v,str) else v; d=np.array(d,float)/np.linalg.norm(d); t=np.array(t,float); return dict(out=out,w=int(w*scale),h=int(h*scale),samples=samples,hair=hair,cam=dict(loc=(t+d*5).tolist(),target=t.tolist(),ortho=o),**kw)
def run(J,n=1,tag='t2b'):
    p=V.W+tag+'.json'; json.dump(J,open(p,'w'),default=float); R=[subprocess.Popen([sys.executable,paths.SCRIPTS+'m2b/cyc.py',p,str(k),str(n)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT) for k in range(n)]
    for r in R:
        o=r.communicate()[0].decode(); print('\n'.join(l for l in o.splitlines() if l.startswith(('hairs','done'))) if r.returncode==0 else o[-1500:])
def flat(p,bg=(150,155,140)):
    import cv2; a=cv2.imread(p,-1).astype(float); al=a[...,3:]/255; return (a[...,:3]*al+np.array(bg)[::-1]*(1-al)).astype(np.uint8)
if __name__=='__main__':
    import cv2; vs=sys.argv[2].split(','); hair=int(sys.argv[3]) if len(sys.argv)>3 else 0; J=[job(v,V.W+f't2_{v}.png',hair,int(sys.argv[4]) if len(sys.argv)>4 else 24,threads=2) for v in vs]; run(J,min(2,len(J))); I=[flat(j['out']) for j in J]; h=min(i.shape[0] for i in I); I=[cv2.resize(i,(int(i.shape[1]*h/i.shape[0]),h),interpolation=cv2.INTER_AREA) for i in I]; c=int(sys.argv[5]) if len(sys.argv)>5 else 3; rows=[np.concatenate(I[k:k+c],1) for k in range(0,len(I),c)]; w=max(r.shape[1] for r in rows); cv2.imwrite(sys.argv[1],np.concatenate([np.pad(r,((0,3),(0,w-r.shape[1]),(0,0))) for r in rows]),[1,90])
