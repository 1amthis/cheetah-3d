"""web frames of a clip: strips and films.  helpers used by the sheets"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from core import *; import cv2,subprocess,json,os
import headshots as HS,bodyshots as BS; from webheads import web; from rig import activation
W=HS.W; LT=dict(BS.L0,keydir=(-.3,1,.55),key=3.4,sky=.9)
_K=None
def skin(p):
    global _K
    if _K is None: _K=Rig().cor[0]
    M=fk(p); e=expand(p); return dict(M={b:np.asarray(M[IX[b]]).ravel().round(6).tolist() for b in ORDER},ks={k.replace(':','_'):round(float(activation(k,e)),5) for k in _K})
def job(p,out,cam,w,h,dpr=1,light=None): return dict(w=w,h=h,cam=cam,light=light or LT,skin=skin(p),out=out,dpr=dpr)
def side(w,tg=(-.17,0,.42),s=1,az=0,el=3): 
    a,e=np.radians([az,el]); d=np.array([np.sin(a)*np.cos(e),s*np.cos(a)*np.cos(e),np.sin(e)]); tg=np.array(tg,float); return dict(loc=(tg+d*4).tolist(),target=tg.tolist(),ortho=w,roll=0)
def shoot(poses,tag,cam,w,h,dpr=1,q='',par=2):
    """renders all poses, `par` browsers at a time; returns BGR pictures on the ground plane colour"""
    J=[job(p,W+f'{tag}_{i:03d}.png',cam(i) if callable(cam) else cam,w,h,dpr) for i,p in enumerate(poses)]; from concurrent.futures import ThreadPoolExecutor
    import webheads; import subprocess as sp
    def run(k): f=W+f'{tag}_{k}.json'; json.dump(J[k::par],open(f,'w'),default=float); r=sp.run(['node',paths.SCRIPTS+'m2b/webshot.mjs',f]+([q] if q else []),capture_output=True,text=True); return [l for l in (r.stdout+r.stderr).splitlines() if 'rror' in l]
    with ThreadPoolExecutor(par) as ex: E=sum(ex.map(run,range(par)),[])
    if E: print('\n'.join(E[:5]))
    return [cv2.imread(j['out'],-1) for j in J]
_R=None
def verts(p):
    global _R
    if _R is None: _R=Rig()
    return _R.pose(p,True)[0][:NS_]
def comp(a,cam,w,h,travel=0.,bg=(150,160,152),gr=(118,132,138),pose=None,back=None):
    """picture over a plain wall and a ground plane with metre marks that move with the ground"""
    a=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA).astype(float) if a.shape[1]!=w else a.astype(float); B_=np.full((h,w,3),bg,float); s=w/cam['ortho']; tg=np.array(cam['target']); d=np.array(cam['loc'])-tg; d/=np.linalg.norm(d); r=np.cross([0,0,1.],d); r/=np.linalg.norm(r); u=np.cross(d,r); prj=lambda P:(w/2+(np.array(P)-tg)@r*s,h/2-(np.array(P)-tg)@u*s)
    ob=abs(d[1])<.9; far=3.2 if ob else .9; y0=prj((-d[0]*far,-d[1]*far,0))[1]; yy=np.arange(h)[:,None,None]; B_=np.where(yy>y0,np.array(gr,float),B_)
    for k in np.arange(-3,3,.25):
        x=((k-travel+3)%6)-3; e=1.6 if ob else .9; p,q=prj((x,-e*np.sign(d[1]),0)),prj((x,e*np.sign(d[1]),0)); cv2.line(B_,tuple(int(v) for v in p),tuple(int(v) for v in q),(100,114,120),1,cv2.LINE_AA)
    if pose is not None:                                                   # soft shadow under the animal, darkest where a foot is on the ground
        X=verts(pose)
        for sg,z0,g in((.05,.45,.38),(.012,.035,.55)):
            P=np.array([w/2,h/2])+np.stack([(np.c_[X[:,:2],X[:,2]*0]-tg)@r,-(np.c_[X[:,:2],X[:,2]*0]-tg)@u],1)*s; k=(P[:,0]>1)&(P[:,0]<w-2)&(P[:,1]>1)&(P[:,1]<h-2); m=np.zeros((h,w),np.float32); np.maximum.at(m,(P[k,1].astype(int),P[k,0].astype(int)),np.exp(-np.maximum(X[k,2],0)/z0).astype(np.float32)); m=cv2.dilate(m,np.ones((3,3))); m=cv2.GaussianBlur(m,(0,0),sg*s,sigmaY=max(1,sg*s*(.35 if not ob else .5))); B_=B_*(1-np.clip(m*1.3,0,1)*g)[:,:,None]
    al=a[...,3:]/255; return (a[...,:3]*al+B_*(1-al)).astype(np.uint8)
def film(ims,out,fps,loops=1):
    h,w=ims[0].shape[:2]; h2,w2=h//2*2,w//2*2; p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w2}x{h2}','-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','18',out],stdin=subprocess.PIPE)
    for _ in range(loops):
        for a in ims: p.stdin.write(a[:h2,:w2].tobytes())
    p.stdin.close(); p.wait(); print(out,round(os.path.getsize(out)/1e6,2),'MB')
