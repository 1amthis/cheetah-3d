"""Fit camera + skeleton pose to 2-D joints digitised on one photo/frame (least squares with pose priors).
spec: {photo,w,h,az,el,scale,dist,pts:{joint:[x,y]},[fix:{param:val}]}  az=0 camera sees the RIGHT flank? no: az is the angle of the camera
around +Z measured from +X (animal's nose): 0 = head-on, 90 = camera at +Y (sees LEFT flank), 180 = behind, -90 = sees RIGHT flank."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import numpy as np, json, sys, subprocess
from scipy.optimize import least_squares
from blockout import J,P,fk,build
W=paths.WORK
PT={'nose':('head',(249.0, 173.3),0),'neck':('neck1',(405,238),0),'croup':('pelvis',(700,190),0),'tail0':('pelvis',(797,232),0),'tail1':('tail0',(818,310),0),'tail2':('tail1',(838,385),0),'tail3':('tail2',(880,430),0),'tail4':('tail3',(925,444),0),'tip':('tail4',(976,440),0),'occ':('head',(345.4, 148.9),0),'withers':('thorax',(437,200),0)}
for s,q in(('L',1),('R',-1)):
    PT.update({'ear'+s:('head',(330.6, 141.5),.070*q),'eye'+s:('head',(275.5, 151.0),.040*q),'scap'+s:('scap'+s,(437,215),.046*q),'shoulder'+s:('scap'+s,(376,275),.074*q),'elbow'+s:('arm'+s,(440,363),.069*q),'carpus'+s:('fore'+s,(432,498),.057*q),'mcp'+s:('carp'+s,(424,550),.055*q),'ftoe'+s:('fpaw'+s,(391,562),.055*q),
     'hip'+s:('pelvis',(758,248),.052*q),'stifle'+s:('fem'+s,(684,366),.062*q),'hock'+s:('tib'+s,(740,476),.051*q),'mtp'+s:('meta'+s,(692,548),.048*q),'htoe'+s:('hpaw'+s,(640,560),.048*q)})
SIG={'lumbar':8,'mid':8,'thorax':8,'pelvis':12,'neck1':25,'neck2':20,'head':25,'tail0':35,'tail1':25,'tail2':25,'tail3':25,'tail4':20,'yaw_lumbar':5,'yaw_mid':5,'yaw_thorax':5,'yaw_neck1':20,'yaw_neck2':20,'yaw_head':30,'yaw_tail0':20,'yaw_tail1':20,'yaw_tail2':20,'yaw_tail3':20,'roll_head':8}
for s in 'LR': SIG.update({'scap'+s:15,'arm'+s:30,'fore'+s:30,'carp'+s:25,'fpaw'+s:25,'fem'+s:35,'tib'+s:30,'meta'+s:30,'hpaw'+s:25,'roll_scap'+s:6,'roll_fem'+s:6})
KEYS=list(SIG); SV=np.array([SIG[k] for k in KEYS],float)
def pt3(M,n):
    b,px,y=PT[n]; p=P(*px); return (M[b]@np.array([p[0],y,p[1],1]))[:3]
def cam(az,el,ro=0):
    a,e=np.radians([az,el]); d=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)]); f=-d; r=np.cross(f,[0,0,1]); r/=np.linalg.norm(r); u=np.cross(r,f); t=np.radians(ro); return d,np.cos(t)*r+np.sin(t)*u,-np.sin(t)*r+np.cos(t)*u
C0=np.array([0,0,.45])
def project(X,c,dist):
    az,el,ls,tx,ty,ro=c; d,r,u=cam(az,el,ro); v=X-C0; z=dist-v@d; k=np.exp(ls)*dist/z; return np.stack([tx+k*(v@r),ty-k*(v@u)],-1)
def fit(sp,verbose=0):
    N=list(sp['pts']); T=np.array([sp['pts'][n][:2] for n in N],float); wt=np.array([sp['pts'][n][2] if len(sp['pts'][n])>2 else 1 for n in N],float); D=sp.get('dist',12.); fx=sp.get('fix',{}); px=sp.get('px_sigma',.012*np.ptp(T,axis=0).max()+2)
    c0=np.array([sp['az'],sp['el'],np.log(sp['scale']),*T.mean(0),0.]); x0=np.r_[c0,np.zeros(len(KEYS))]; cs=np.array([sp.get('azs',12),sp.get('els',4),sp.get('ss',.15),1e4,1e4,sp.get('ros',1.5)])
    prior=np.array([fx.get(k,0) for k in KEYS],float)
    def unpack(x): return dict(zip(KEYS,x[6:]*SV+prior))
    def res(x):
        M=fk(unpack(x)); X=np.array([pt3(M,n) for n in N]); e=(project(X,x[:6]*1,D)-T)*wt[:,None]/px
        return np.r_[e.ravel(),(x[:6]-c0)/cs,x[6:]]
    r=least_squares(res,x0,method='trf',x_scale=np.r_[10,5,.1,50,50,2,np.ones(len(KEYS))],max_nfev=200); pose=unpack(r.x); M=fk(pose); X=np.array([pt3(M,n) for n in N]); e=np.linalg.norm(project(X,r.x[:6],D)-T,axis=1)
    return pose,r.x[:6],dict(zip(N,e.round(1))),M
def jobs(name,sp,pose,c,M,vox=.005,gz=None):
    V,T,_=build(pose,vox); np.savez(W+f'f3_{name}.npz',V=V,T=T); D=sp.get('dist',12.); az,el,ls,tx,ty,ro=c; d,r,u=cam(az,el,0); w,h=sp['w'],sp['h']; f=np.exp(ls)*D; m=max(w,h)
    feet=[pt3(M,k+s)[2] for k in('ftoe','htoe') for s in 'LR']; g=min(feet)-.012 if gz is None else gz
    return dict(npz=W+f'f3_{name}.npz',out=W+f'f3_{name}.png',w=w,h=h,ground=g,noground=sp.get('noground',False),samples=8,cam=dict(loc=(C0+d*D).tolist(),target=C0.tolist(),lens=f*36/m,sx=-(tx-w/2)/m,sy=(ty-h/2)/m,roll=-ro))
if __name__=='__main__':
    from PIL import Image
    S=json.load(open(sys.argv[1])); names=sys.argv[2:] or [k for k in S if k[0]!='_']; J_=[]; R={}
    for n in names:
        sp=S[n]; im=Image.open(paths.photo(sp['photo'])); sp['w'],sp['h']=im.size; pose,c,e,M=fit(sp); R[n]=dict(pose={k:round(v,1) for k,v in pose.items()},cam=c.tolist(),err=e); print(n,'az %.0f el %.1f scale %.0f px/m'%(c[0],c[1],np.exp(c[2])),'mean err px %.1f'%np.mean(list(e.values())),'worst',sorted(e.items(),key=lambda t:-t[1])[:3]); J_.append(jobs(n,sp,pose,c,M))
    json.dump(R,open(W+'f3_result.json','w'),default=float,indent=1); json.dump(J_,open(W+'f3_jobs.json','w'))
    r=subprocess.run([sys.executable,paths.SCRIPTS+'render_clay.py',W+'f3_jobs.json'],capture_output=True,text=True); print(r.stderr[-800:] if r.returncode else 'rendered')
    for n in names:
        sp=S[n]; a=Image.open(paths.photo(sp['photo'])).convert('RGB'); b=Image.open(W+f'f3_{n}.png').convert('RGB'); o=Image.blend(a,b,.5); c=sp.get('crop',[0,0,*a.size]); H=400; I=[x.crop(c) for x in(a,b,o)]; I=[x.resize((int(x.width*H/x.height),H),3) for x in I]; O=Image.new('RGB',(sum(x.width for x in I)+8,H)); x0=0
        for x in I: O.paste(x,(x0,0)); x0+=x.width+4
        O.save(W+f'cmp3_{n}.png')
