"""Fit camera + rig pose to a photo: digitised joints first, then the outline of the skinned mesh against the photo outline.
az = camera angle round +Z from the nose (90 = sees the LEFT flank, -90 = RIGHT)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np, json, sys, cv2, os
from scipy.optimize import least_squares
from rig import *
W_=paths.WORK
def q3(px,py,y=0.): return pp(px,py,y)
ec=Z['eyec']
PT={'nose':('head',hp(0,4,0)),'occ':('head',q3(345.4,142,0)),'neck':('neck1',q3(405,238)),'croup':('pelvis',q3(700,189)),'tail0':('tail0',q3(800,240)),'tail1':('tail1',q3(811,305)),'tail2':('tail3',q3(836,390)),'tail3':('tail5',q3(880,425)),'tail4':('tail7',q3(925,435)),'tip':('tail9',q3(977,434)),
 'withers':('thorax',q3(437,199)),'backmid':('l4',q3(570,211)),'lumtop':('l2',q3(645,196)),'chestbot':('thorax',q3(482,356)),'waist':('l2',q3(655,294)),'chin':('head',hp(38,-80,0))}
for s,q in(('L',1),('R',-1)):
    PT.update({'ear'+s:('head',Z['earc']*[1,q,1]+np.array([-.008,.028*q,.034])),'eye'+s:('head',ec*[1,q,1]+np.array([.013,.006*q,0])),'scap'+s:('scap'+s,q3(437,215,.046*q)),'shoulder'+s:('scap'+s,q3(376,275,.078*q)),'elbow'+s:('arm'+s,q3(441,363,.067*q)),'carpus'+s:('fore'+s,q3(432,498,.052*q)),'mcp'+s:('carp'+s,q3(424,550,.049*q)),'ftoe'+s:('fpaw'+s,q3(391,562,.049*q)),
     'hip'+s:('pelvis',q3(758,248,.052*q)),'stifle'+s:('fem'+s,q3(684,366,.067*q)),'hock'+s:('tib'+s,q3(740,476,.053*q)),'mtp'+s:('meta'+s,q3(692,548,.049*q)),'htoe'+s:('hpaw'+s,q3(640,560,.049*q))})
SIG0={'lumbar':8,'mid':8,'chest':8,'pelvis':12,'neck1':22,'neckb':28,'head':25,'tl0':35,'tl1':30,'tl2':30,'tl3':30,'tl4':25,'yaw_lumbar':5,'yaw_mid':5,'yaw_chest':5,'yaw_neck1':18,'yaw_neckb':25,'yaw_head':28,'yaw_tl0':20,'yaw_tl1':20,'yaw_tl2':20,'yaw_tl3':20,'roll_head':10,'jaw':2.,'belly':.35,'roll_neckb':6}
for s in 'LR': SIG0.update({'scap'+s:15,'arm'+s:30,'fore'+s:30,'carp'+s:25,'fpaw'+s:25,'fem'+s:35,'tib'+s:30,'meta'+s:30,'hpaw'+s:25,'roll_scap'+s:5,'roll_arm'+s:7,'roll_fem'+s:7,'yaw_fem'+s:8,'htoes'+s:15,'ftoes'+s:15})
GAL=dict(SIG0)
for k in GAL:
    if k in('jaw','belly'): continue
    if k.startswith(('yaw','roll')): GAL[k]=2.
    elif k in('lumbar','mid'): GAL[k]=22
    elif k=='chest': GAL[k]=15
    elif k=='pelvis': GAL[k]=30
    elif k.startswith('tl'): GAL[k]=50
    elif k.startswith('scap'): GAL[k]=25
    elif k in('neck1','neckb','head'): GAL[k]=28
    elif 'toes' in k: GAL[k]=20
    else: GAL[k]=60
def cam(az,el,ro=0):
    a,e=np.radians([az,el]); d=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)]); f=-d; r=np.cross(f,[0,0,1]); r/=np.linalg.norm(r); u=np.cross(r,f); t=np.radians(ro); return d,np.cos(t)*r+np.sin(t)*u,-np.sin(t)*r+np.cos(t)*u
C0=np.array([0,0,.45])
def project(X,c,dist):
    az,el,ls,tx,ty,ro=c; d,r,u=cam(az,el,ro); v=X-C0; z=dist-v@d; k=np.exp(ls)*dist/z; return np.stack([tx+k*(v@r),ty-k*(v@u)],-1)
HEADB=[IX[b] for b in ORDER if b in('head','jaw') or b[:3] in('ear','eye','lid')]
def scalehead(M,hs):
    if hs==1: return M
    c=B['head'][1]; S_=np.eye(4)*hs; S_[3,3]=1; S_[:3,3]=c*(1-hs); H=M[IX['head']]; A=H@S_@np.linalg.inv(H); M=M.copy()
    for i in HEADB: M[i]=A@M[i]
    return M
SKF=F[(F<NS_).all(1)]
def silh(X2,w,h):
    m=np.zeros((h,w),np.uint8); q=np.round(X2[SKF]*8).astype(np.int32); a=np.abs((X2[SKF[:,0]]-X2[SKF[:,2]])).max(1)<w; 
    for poly in q[a]: cv2.fillConvexPoly(m,poly,255,shift=3)
    return m
LIM={'tl':(-105,80),'scap':(-34,40),'arm':(-70,75),'fore':(-38,118),'carp':(-115,48),'fpaw':(-70,70),'fem':(-75,85),'tib':(-118,45),'meta':(-50,108),'hpaw':(-70,60)}   # soft joint limits, degrees from rest
RIG=None
def rig():
    global RIG
    if RIG is None: RIG=Rig()
    return RIG
class Fit:
    def __init__(s,sp,sig=None,free_head=False):
        s.sp=sp; s.sig=dict(sig or SIG0); s.sig.update(sp.get('sig',{})); s.keys=list(s.sig); s.sv=np.array([s.sig[k] for k in s.keys],float); [s.sig.setdefault(k,8) for k in sp.get('fix',{})]; s.keys=list(s.sig); s.sv=np.array([s.sig[k] for k in s.keys],float); s.prior=np.array([sp.get('fix',{}).get(k,0) for k in s.keys],float); s.N=[n for n in sp['pts'] if n in PT]; s.T=np.array([sp['pts'][n][:2] for n in s.N],float); s.wt=np.array([sp['pts'][n][2] if len(sp['pts'][n])>2 else 1 for n in s.N],float); s.D=sp.get('dist',12.); s.free=free_head; s.px=sp.get('px_sigma',.012*np.ptp(s.T,axis=0).max()+2)
        s.c0=np.array([sp['az'],sp['el'],np.log(sp['scale']),*(sp.get('t0') or s.T.mean(0)),0.]); s.cs=np.array([sp.get('azs',12),sp.get('els',4),sp.get('ss',.15),1e4,1e4,sp.get('ros',1.5)]); s.x=np.r_[s.c0,np.zeros(len(s.keys)),0.,0.]; s.D0=s.D; s.dsig=sp.get('ds',.35)
        s.Ib=np.array([IX[PT[n][0]] for n in s.N]); s.Xb=np.array([np.r_[PT[n][1],1] for n in s.N]); s.con=None; s.r=rig(); s.wl=1.; s.li=np.array([i for i,k in enumerate(s.keys) if k[:-1] in LIM and (k[:2]!='tl' or k=='tl0')]); s.lo_=np.array([LIM[s.keys[i][:-1]][0] for i in s.li]); s.hi_=np.array([LIM[s.keys[i][:-1]][1] for i in s.li])
    def pose(s,x): return {k:float(v) for k,v in zip(s.keys,x[6:-2]*s.sv+s.prior)}
    def M(s,x): return scalehead(fk(s.pose(x)),float(np.exp(x[-1]*.06)) if s.free else 1)
    def res(s,x):
        M=s.M(x); D_=s.D0*np.exp(x[-2]*s.dsig); X=np.einsum('nij,nj->ni',M[s.Ib][:,:3],s.Xb); e=(project(X,x[:6],D_)-s.T)*s.wt[:,None]/s.px*s.wl; R=[e.ravel(),(x[:6]-s.c0)/s.cs,x[6:-2]*s.sp.get('pw',1),[x[-2]],[x[-1]*(1 if s.free else 10)]]
        a=x[6:-2][s.li]*s.sv[s.li]+s.prior[s.li]; R.append((np.maximum(a-s.hi_,0)-np.maximum(s.lo_-a,0))/6)
        if s.con is not None:
            v,t,n,w=s.con; Tm=np.einsum('nk,kij->nij',s.r.W[v],M); Y=np.einsum('nij,nj->ni',Tm[:,:3],s.Vc[v]); r=((project(Y,x[:6],D_)-t)*n).sum(1)/s.px; R.append(s.ws*w*np.sign(r)*np.minimum(np.abs(r),3+.2*np.abs(r)))
        return np.concatenate(R)
    def solve(s,n=60): s.x=least_squares(s.res,s.x,x_scale=np.r_[10,5,.1,50,50,2,np.ones(len(s.keys)+2)],max_nfev=n).x; s.D=float(s.D0*np.exp(s.x[-2]*s.dsig))
    def mesh(s,corr=False):
        M=s.M(s.x)
        if corr:
            X=s.r.pose(s.pose(s.x),True)[0]
            if s.free: X2=X; M0=fk(s.pose(s.x)); X=(s.r.lbs(M)[0]-s.r.lbs(M0)[0])+X2
            return X
        return s.r.lbs(M)[0]
    def icp(s,mask,ignore=None,rounds=6,n=220,ws=.5,rmax=.09):
        """outline points of the photo pull the silhouette rim of the mesh"""
        s.ws=ws; h,w=mask.shape; cs,_=cv2.findContours((mask>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); C=max(cs,key=len)[:,0].astype(float); nx=np.roll(C,-4,0)-np.roll(C,4,0); nx/=np.linalg.norm(nx,axis=1,keepdims=True)+1e-9; Cn=np.stack([nx[:,1],-nx[:,0]],1); ok=(C[:,0]>3)&(C[:,0]<w-4)&(C[:,1]>3)&(C[:,1]<h-4)
        if ignore is not None: ok&=ignore[C[:,1].astype(int),C[:,0].astype(int)]==0
        C,Cn=C[ok],Cn[ok]
        for r in range(rounds):
            s.Vc=np.c_[s.r.rest(s.pose(s.x)),np.ones(len(V0))]; X2=project(s.r.lbs(s.M(s.x),s.Vc[:,:3])[0][:NS_],s.x[:6],s.D); m=silh(X2,w,h); cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if not cs: return
            E=max(cs,key=len)[:,0].astype(float); t=np.roll(E,-4,0)-np.roll(E,4,0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9; En=np.stack([t[:,1],-t[:,0]],1); q=np.linspace(0,len(C)-1,n).astype(int); R=rmax*np.ptp(C,axis=0).max()*(1 if r<rounds/2 else .6)
            d=np.linalg.norm(C[q][:,None]-E[None],axis=2)+R*1.2*(1-(Cn[q]@En.T)); k=d.argmin(1); good=d[np.arange(len(q)),k]<R; vi=cKDTree(X2).query(E[k])[1]; s.con=(vi[good],C[q][good],Cn[q][good],np.full(good.sum(),np.sqrt(60./n)*1.)); s.solve(12)
        s.good=float(good.mean())
    def iou(s,mask,ignore=None,X=None):
        h,w=mask.shape; m=silh(project((s.mesh(True) if X is None else X)[:NS_],s.x[:6],s.D),w,h)>0; g=mask>127
        if ignore is not None: m&=ignore==0; g=g&(ignore==0)
        return float((m&g).sum()/(m|g).sum())
    def err(s):
        X=np.einsum('nij,nj->ni',s.M(s.x)[s.Ib][:,:3],s.Xb); e=np.linalg.norm(project(X,s.x[:6],s.D)-s.T,axis=1); return dict(zip(s.N,e.round(1).tolist()))
    def job(s,name,X=None,mark=None,**kw):
        X=s.mesh(True) if X is None else X; p=W_+f'fx_{name}.npz'; mat=Z['mat'].copy()
        if mark is not None: mat=np.where((mat==0)&(mark[F].mean(1)>.5),5,mat)
        np.savez(p,V=X,F=F,mat=mat,dark=Z['dark']); az,el,ls,tx,ty,ro=s.x[:6]; d,r,u=cam(az,el,0); w,h=s.sp['w'],s.sp['h']; f=np.exp(ls)*s.D; m=max(w,h); j=dict(npz=p,out=W_+f'fx_{name}.png',w=w,h=h,samples=10,alpha=1,cam=dict(loc=(C0+d*s.D).tolist(),target=C0.tolist(),lens=f*36/m,sx=-(tx-w/2)/m,sy=(ty-h/2)/m,roll=ro)); j.update(kw); return j
