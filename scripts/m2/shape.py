"""Rest-pose shape of the cheetah (left half, y>=0), in metres. +X forward, +Y left, +Z up.
Sagittal outline = slices (top point T, bottom point B) traced on photo n618 (body) and o11 (head); half-widths from front/rear photos.
Muscle masses are lofts unioned on a signed-distance grid. Everything is hand-authored; no photo pixels, no third-party mesh."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter
K=0.0021                                   # metres per n618 pixel
P=lambda px,py:(np.array([(577-px)*K,(565-py)*K]))
HS=1.0                                     # head scale about the atlas (1.0 = o11 head at 0.63 mm/px, nose-occiput 0.205 m)
KH=0.30; ATLAS=np.array([338.,160.])       # n618 px
def h2n(x,y):                              # o11 px -> n618 px
    q=np.array([253+(640-x)*KH,171-(262-y)*KH]); return ATLAS+(q-ATLAS)*HS
MH=KH*K                                    # metres per o11 px (before HS)
def hp(s,h,y):                             # head point: s px behind the nose tip, h px above it, y px lateral -> metres
    q=h2n(640-s,262-h); p=P(*q); return np.array([p[0],y*MH*HS,p[1]])
# ---- head slices, o11 px, mouth closed: T, B, half-widths at t=.04 .15 .32 .5 .68 .85 .96 from top to bottom
TT=np.array([.04,.15,.32,.5,.68,.85,.96])
HEAD=[((637,252),(596,337),(15,19.5,25.5,34,32,23,15)),
 ((629,242),(589,343),(17,21.5,27,38,37,28,18)),
 ((618,230),(577,345),(16.5,22.5,28.5,40,42,32,20)),
 ((607,215),(563,345),(16,24,32.5,45,48,36,23)),
 ((599,201),(548,343),(17,26,35,46,49,38,25)),
 ((593.5,187),(533,341),(18,27,36,47,51,40,27)),
 ((587.5,173.5),(517,341),(19,27,36,49,55,44,28)),
 ((580.5,159.5),(500,342),(23,31,37,54,61,48,30)),
 ((569.5,145.5),(482,346),(32,41,38,62,69,53,32)),
 ((552.5,134),(464,354),(39,54,51,73,76,58,35)),
 ((529.5,123),(447,364),(44,67,72,83,80,62,38)),
 ((500,113),(432,376),(47,73,87,88,80,63,41)),
 ((465,109),(418,391),(48,76,94,92,83,66,43)),
 ((430,108),(404,408),(48,76,95,93,85,69,46)),
 ((397,111),(389,430),(47,74,92,93,88,74,49)),
 ((362,121),(372,461),(45,71,89,94,93,81,54))]
# ---- neck and trunk slices, n618 px; half-widths in mm at the same t
BODY=[((350,141),(338,243),(26,43,55,62,62,54,36)),
 ((364,153),(343,257),(26,43,56,64,65,58,40)),
 ((380,166),(351,274),(25,42,57,68,71,65,46)),
 ((396,178),(356,294),(24,41,58,73,79,74,52)),
 ((414,188),(361,316),(24,41,61,79,87,80,54)),
 ((432,196),(371,336),(25,43,65,84,90,78,48)),
 ((450,202),(390,350),(26,46,70,87,88,68,38)),
 ((468,207),(414,356),(28,50,74,88,84,60,32)),
 ((486,211),(441,357),(30,53,77,88,82,59,32)),
 ((505,213),(470,356),(31,55,79,89,83,63,36)),
 ((525,214),(500,354),(32,56,80,90,86,68,40)),
 ((545,213),(530,349),(32,56,79,89,86,69,42)),
 ((565,211),(556,341),(32,55,77,86,83,67,42)),
 ((585,208),(580,331),(32,54,74,81,78,63,41)),
 ((605,204),(604,318),(32,53,70,75,71,58,38)),
 ((625,200),(626,306),(32,52,67,70,66,54,36)),
 ((645,196),(646,298),(33,52,66,68,63,52,35)),
 ((665,191),(666,293),(33,53,67,69,63,51,34)),
 ((685,189),(686,291),(33,54,69,71,63,50,33)),
 ((705,188),(707,291),(33,55,71,73,63,49,32)),
 ((725,191),(729,290),(33,55,71,73,62,47,30)),
 ((745,195),(751,288),(32,53,69,70,59,44,28)),
 ((765,202),(770,280),(30,49,63,64,55,41,26)),
 ((781,211),(785,270),(27,43,53,54,48,36,23)),
 ((792,222),(797,260),(23,35,42,42,38,30,20))]
def _slices():
    T=[];B=[];W=[]
    for t,b,w in HEAD: T.append(h2n(*t)); B.append(h2n(*b)); W.append(np.array(w)*MH*HS)
    for t,b,w in BODY: T.append(t); B.append(b); W.append(np.array(w)*1e-3)
    return np.array([P(*q) for q in T]),np.array([P(*q) for q in B]),np.array(W)
NH=len(HEAD); NS=NH+len(BODY)
class Surf:
    """u = slice number (0 behind the nose pad .. NS-1 at the rump), th = 0 dorsal .. pi ventral"""
    def __init__(s):
        T,B,W=_slices(); u=np.arange(len(T)); s.T=PchipInterpolator(u,T,axis=0); s.B=PchipInterpolator(u,B,axis=0); th=np.arccos(1-2*TT); E=W/np.sin(th)
        E=np.concatenate([E[:,:1],E,E[:,-1:]],1); s.ang=np.r_[0,th,np.pi]
        # smooth across theta with an even/periodic extension so the midline has no crease
        a=np.r_[-s.ang[1:3][::-1],s.ang,2*np.pi-s.ang[-3:-1][::-1]]; Ex=np.concatenate([E[:,1:3][:,::-1],E,E[:,-3:-1][:,::-1]],1); g=np.linspace(0,np.pi,97); s.g=g
        s.W=PchipInterpolator(u,gaussian_filter(np.stack([PchipInterpolator(a,e)(g) for e in Ex]),(0,2.5),mode='nearest'),axis=0)
    def __call__(s,u,th):
        u=np.clip(np.asarray(u,float),0,NS-1); th=np.asarray(th,float); T,B=s.T(u),s.B(u); W=s.W(u); k=np.clip(th/np.pi*96,0,96); i=np.minimum(k.astype(int),95); f=k-i; r=np.arange(len(u)); w=W[r,i]*(1-f)+W[r,i+1]*f
        t=(1-np.cos(th))/2; p=T+(B-T)*t[:,None]; return np.stack([p[:,0],w*np.sin(th),p[:,1]],-1)
# ---- muscle masses (left side): n618 px, lateral centre m, half-depth px in the sagittal plane, half-width m
def L(*r): return np.array(r,float)
MASS={
 'scapula':(L((445,213,.037,21,.015),(434,225,.050,33,.024),(416,246,.063,38,.030),(396,272,.071,32,.034),(384,290,.073,25,.034)),.022),
 'upperarm':(L((385,286,.073,27,.035),(402,314,.075,32,.036),(422,342,.072,29,.034),(430,366,.067,25,.032)),.018),
 'triceps':(L((456,236,.056,20,.020),(459,272,.067,25,.028),(452,312,.071,23,.030),(446,342,.069,14,.024),(448,360,.067,9,.017)),.016),
 'pectoral':(L((372,300,.036,18,.034),(392,334,.040,22,.036),(418,350,.044,22,.030)),.020),
 'forearm':(L((430,366,.067,25,.032),(432,390,.063,22.5,.031),(433.5,410,.060,20.3,.028),(433.5,440,.057,16.8,.0235),(432.5,470,.054,14.2,.0200),(432,488,.052,13.4,.0205)),.012),
 'wrist':(L((432,488,.052,13.4,.0205),(431.5,501,.051,14.2,.0245),(430,515,.050,12.8,.0225),(428,532,.049,12.2,.0245)),.010),
 'wristpad':(L((443,500,.050,5,.008),(446.5,511,.051,6.5,.0095),(443,520,.050,4,.007)),.006),
 'glute':(L((722,221,.042,23,.026),(752,232,.048,27,.029),(776,250,.046,20,.026)),.030),
 'tailroot':(L((764,226,0,26,.030),(782,236,0,24,.032),(795,249,0,20.5,.031),(803,265,0,17.5,.030),(808,282,0,15.2,.028),(811,302,0,13.6,.027),(812.5,322,0,13,.0265),(815,344,0,12.6,.026)),.030),
 'quads':(L((742,238,.050,34,.032),(722,274,.063,42,.041),(706,312,.069,37,.043),(696,345,.070,28.5,.038),(693,372,.067,23.5,.031)),.018),
 'hams':(L((786,246,.034,15,.022),(778,280,.050,19,.031),(767,300,.058,21,.034),(753,322,.063,22,.034),(735,358,.066,18,.029),(725,390,.064,13,.022),(720,412,.062,10,.018)),.014),
 'crus':(L((693,372,.067,23.5,.031),(699,396,.064,22,.027),(706,420,.061,16,.0225),(712,444,.058,11.5,.0185),(717,463,.055,12,.0190),(720,479,.053,14.5,.0215)),.012),
 'calf':(L((722,392,.063,13,.021),(724,412,.061,11.5,.018),(729,436,.058,7,.0105),(735.5,456,.055,4.6,.0072),(740.5,470,.053,5.8,.0105),(741,480,.053,6.0,.0120)),.007),
 'hockweb':(L((714,440,.058,16,.0080),(724,458,.056,14,.0070),(728,474,.054,14,.0110)),.007),
 'metatarsus':(L((722,480,.053,17,.0205),(716,498,.052,13.8,.0175),(708,514,.051,11.6,.0170),(699,528,.050,11.2,.0185),(690,539,.049,11.5,.0215)),.012)}
def loft_sd(st,X):
    """X (N,3) metres; approximate signed distance to an elliptical loft"""
    C=np.stack([(577-st[:,0])*K,st[:,2],(565-st[:,1])*K],-1); A=st[:,3]*K; B=st[:,4]; out=np.full(len(X),1.0,np.float32)
    n=5; t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; tt=np.interp(np.linspace(0,len(t)-1,(len(t)-1)*n+1),np.arange(len(t)),t); f=lambda Q:PchipInterpolator(t,Q,axis=0)(tt); C,A,B=f(C),f(A),f(B)
    for i in range(len(C)-1):
        c0,c1=C[i],C[i+1]; d=c1-c0; ln=np.linalg.norm(d); u=d/ln; v=np.array([0,1.,0]); v=v-u*(v@u); v/=np.linalg.norm(v); w=np.cross(u,v); q=X-c0; a0=q@u; tq=np.clip(a0/ln,0,1); a=A[i]+(A[i+1]-A[i])*tq; b=B[i]+(B[i+1]-B[i])*tq; e=np.minimum(a,b); z=a0-tq*ln; pw=q@w; pv=q@v
        k0=np.sqrt((z/e)**2+(pw/a)**2+(pv/b)**2)+1e-9; k1=np.sqrt((z/e**2)**2+(pw/a**2)**2+(pv/b**2)**2)+1e-9; out=np.minimum(out,(k0*(k0-1)/k1).astype(np.float32))
    return out
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
class Body:
    """signed-distance grid of trunk slices + masses (left half, mirrored field)"""
    def __init__(s,vox=.0032):
        S=Surf(); s.S=S; U,H=np.meshgrid(np.linspace(6,NS-1,900),np.linspace(0,np.pi,181),indexing='ij'); X=S(U.ravel(),H.ravel()).reshape(900,181,3); du=np.gradient(X,axis=0); dh=np.gradient(X,axis=1); N=np.cross(dh,du); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12
        c=(S.T(U[:,0])+S.B(U[:,0]))/2; o=X-np.stack([c[:,0],0*c[:,0],c[:,1]],-1)[:,None]; N*=np.sign((N*o).sum(-1,keepdims=True)); pts=X.reshape(-1,3); nr=N.reshape(-1,3); m=np.abs(np.concatenate([H.ravel()*0+1]))>0
        s.vox=vox; s.lo=np.array([-.58,-.012,-.01]); s.hi=np.array([.66,.150,.94]); n=np.ceil((s.hi-s.lo)/vox).astype(int); ax=[s.lo[i]+vox*np.arange(n[i]) for i in range(3)]; G=np.stack(np.meshgrid(*ax,indexing='ij'),-1).reshape(-1,3).astype(np.float32); Gm=G.copy(); Gm[:,1]=np.abs(Gm[:,1])
        d,i=cKDTree(pts).query(Gm,workers=4,distance_upper_bound=.09); ok=np.isfinite(d); F=np.full(len(G),.09,np.float32); q=Gm[ok]-pts[i[ok]]; F[ok]=d[ok]*np.sign((q*nr[i[ok]]).sum(-1)+1e-12)
        zc=np.interp(Gm[:,0],c[::-1,0],c[::-1,1]); far=~ok&(np.abs(Gm[:,2]-zc)<.05)&(Gm[:,1]<.03)&(Gm[:,0]>-.44)&(Gm[:,0]<.55); F[far]=-.05
        for nme,(st,k) in MASS.items():
            xy=(577-st[:,0])*K; zz=(565-st[:,1])*K; r=st[:,3].max()*K+.05; m=(Gm[:,0]>xy.min()-r)&(Gm[:,0]<xy.max()+r)&(Gm[:,2]>zz.min()-r)&(Gm[:,2]<zz.max()+r); F[m]=smin(F[m],loft_sd(st,Gm[m]),k)
        F=gaussian_filter(F.reshape(n),.6); g=G.reshape(*n,3); r=np.sqrt(((g[...,0]-(577-797)*K)/.040)**2+((g[...,2]-(565-250)*K)/.055)**2); w=np.clip(1.6-r,0,1)          # soften where the open trunk end meets the tail root
        s.F=F*(1-w)+gaussian_filter(F,3.2)*w
    def sd(s,X):
        q=(np.asarray(X)*[1,1,1]-s.lo)/s.vox; return map_coordinates(s.F,q.T,order=1,mode='nearest')
    def grad(s,X,e=.0025):
        g=np.stack([s.sd(X+e*np.eye(3)[i])-s.sd(X-e*np.eye(3)[i]) for i in range(3)],-1); return g/(np.linalg.norm(g,axis=-1,keepdims=True)+1e-9)
    def project(s,X,it=6,step=.9):
        X=np.array(X,float); sg=np.where(X[:,1]<0,-1.,1.); X[:,1]*=sg
        for _ in range(it): X-=step*np.clip(s.sd(X),-.02,.02)[:,None]*s.grad(X); X[:,1]=np.maximum(X[:,1],0)
        X[:,1]*=sg; return X
    def ray(s,X,N,r=.045,n=61):
        """nearest inside-to-outside crossing along +-N; returns signed step (nan if none)"""
        X=np.array(X,float); N=np.array(N,float); sg=np.where(X[:,1]<0,-1.,1.); X[:,1]*=sg; N[:,1]*=sg; t=np.linspace(-r,r,n); D=np.stack([s.sd(X+N*a) for a in t],1); c=(D[:,:-1]<0)&(D[:,1:]>=0); tc=t[:-1]+(t[1]-t[0])*D[:,:-1]/(D[:,:-1]-D[:,1:]+1e-12); tc=np.where(c,tc,np.inf); k=np.abs(tc).argmin(1); q=tc[np.arange(len(X)),k]; return np.where(np.isfinite(q),q,np.nan)
    @staticmethod
    def cached(path=paths.WORK+'body_sdf.npz'):
        """rebuild only when this file changed"""
        import os,hashlib; h=hashlib.md5(open(__file__,'rb').read()).hexdigest()
        if os.path.exists(path):
            z=np.load(path)
            if str(z['h'])==h: b=Body.__new__(Body); b.S=Surf(); b.vox=float(z['vox']); b.lo=z['lo']; b.hi=z['hi']; b.F=z['F']; return b
        b=Body(); np.savez(path,h=h,vox=b.vox,lo=b.lo,hi=b.hi,F=b.F); return b
# ---- face: masses in o11 px (s behind the nose tip, h above it, y lateral, r radius); + union, - carve; last = blend width
EYE=dict(c=(129,69,45.5),R=23.5)                      # from the front (o207, n614) the iris centre is 48 px off the midline, from the side (o11) the iris runs from s 107 to 121
HM=[('+',((82,88,16,8),(94,97,33,10),(114,101,52,10),(142,96,69,8),(172,86,78,4)),17),         # brow ridge
 ('+',((104,40,44,9),(132,36,62,11),(166,38,79,12),(206,46,88,10)),14),             # cheekbone
 ('+',((25,-28,14.5,16),(38,-33,22.5,20),(58,-34,29,20),(80,-34,36.5,16),(102,-33,47,12),(124,-32,60,9)),14),                           # whisker pad
 ('+',((40,-60,0,12),(42,-60,9,10)),10), ('+',((22,-31,10,13),(34,-38,19,17),(50,-41,29,18),(66,-41,35,15)),8),     # chin; then the lower, fuller front of the whisker pads (n614, o46)
                                           # chin
 ('+',((150,-30,54,24),(196,-2,66,28)),20),
 ('+',((214,52,74,18),(236,16,80,24),(230,-24,78,22),(212,-56,64,18)),16),           # cheek ruff in front of the ear and over the jaw angle (o46, o270)
 ('-',((284,4,106,16),(276,-30,108,16),(262,-72,102,16)),16),                       # crease between ruff and neck (o11, o270)                                         # masseter
 ('-',((88,56,45,7),(84,28,54,6),(78,2,60,5)),16),                                  # tear trough: inner eye corner to the pad
 ('-',((108,-4,86,14),(92,-16,75,11)),18),                                          # hollow between cheekbone and pad
 ('-',((104,-50,69,10),(122,-48,74,12),(140,-45,81,13),(160,-42,92,11)),16),                                               # lip crease at the mouth corner
 ('-',((46,108,0,6),(76,140,0,6)),10),                                              # forehead furrow
 ('-',((180,96,110,15),(204,112,110,15)),18),                                       # temple behind the brow
 ('-',((84,64,32,6),(94,67,37,9),(106,71,46,13)),9),
 ('+',((94,86,31,5.5),(106,90,44,6.5),(122,89,57,6)),9),                              # flesh between the brow and the upper lid: the lid sits right under the brow, no hollow (n614, o207)
 ('+',((112,44,57,9),(126,46,64,9),(142,52,69,8)),12),                               # lower lid to cheekbone
 ('-',((15,-11,25,2.2),(24,-8.5,29,3.2),(33,-5,31,3)),5)]            # nostril slit running back along the wing (o11, o270)                                             # eye socket
def smax(a,b,k): return -smin(-a,-b,k)
def cone_sd(pts,X):
    P_=np.array(pts,float); out=np.full(len(X),1e3,np.float32)
    if len(P_)==1: return np.linalg.norm(X-P_[0,:3],axis=1)-P_[0,3]
    for a,b in zip(P_[:-1],P_[1:]): d=b[:3]-a[:3]; t=np.clip((X-a[:3])@d/(d@d),0,1); out=np.minimum(out,np.linalg.norm(X-a[:3]-t[:,None]*d,axis=1)-(a[3]+(b[3]-a[3])*t))
    return out
class Face:
    """signed-distance grid of the head in head pixels (s,h,y>=0)"""
    def __init__(s,vox=2.2):
        import hashlib,os; h=hashlib.md5(repr((HEAD,BODY[:3],HS,vox,290)).encode()).hexdigest()[:10]; pth=paths.WORK+'face_%s.npz'%h
        s.vox=vox; s.lo=np.array([-12.,-290.,-6.]); s.hi=np.array([330.,185.,150.]); n=np.ceil((s.hi-s.lo)/vox).astype(int); ax=[s.lo[i]+vox*np.arange(n[i]) for i in range(3)]; G=np.stack(np.meshgrid(*ax,indexing='ij'),-1).reshape(-1,3).astype(np.float32); G[:,2]=np.abs(G[:,2])
        if os.path.exists(pth): F=np.load(pth)['F']
        else:
            S_=Surf(); U,H=np.meshgrid(np.linspace(0,18.5,520),np.linspace(0,np.pi,161),indexing='ij'); X=s.toh(S_(U.ravel(),H.ravel())).reshape(520,161,3); N=np.cross(np.gradient(X,axis=1),np.gradient(X,axis=0)); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12; c=(X[:,0]+X[:,-1])/2; o=X-c[:,None]; N*=np.sign((N*o).sum(-1,keepdims=True)); d,i=cKDTree(X.reshape(-1,3)).query(G,workers=4); F=(d*np.sign(((G-X.reshape(-1,3)[i])*N.reshape(-1,3)[i]).sum(-1)+1e-9)).astype(np.float32); np.savez(pth,F=F)
        for op,pts,k in HM:
            P_=np.array(pts,float); r=P_[:,3].max()+k*2; m=((G>P_[:,:3].min(0)-r)&(G<P_[:,:3].max(0)+r)).all(1); d=cone_sd(pts,G[m]); F[m]=smin(F[m],d,k) if op=='+' else smax(F[m],-d,k)
        s.F=gaussian_filter(F.reshape(n),.7)
    @staticmethod
    def toh(X):
        """metres -> head px"""
        X=np.asarray(X,float); qx=577-X[...,0]/K; qy=565-X[...,2]/K; qx=ATLAS[0]+(qx-ATLAS[0])/HS; qy=ATLAS[1]+(qy-ATLAS[1])/HS; return np.stack([(qx-253)/KH,-(qy-171)/KH,X[...,1]/(MH*HS)],-1)
    @staticmethod
    def tom(Q): p=ATLAS+(np.stack([253+Q[...,0]*KH,171-Q[...,1]*KH],-1)-ATLAS)*HS; return np.stack([(577-p[...,0])*K,Q[...,2]*MH*HS,(565-p[...,1])*K],-1)
    def sdq(s,Q): return map_coordinates(s.F,((Q-s.lo)/s.vox).T,order=1,mode='nearest')
    def project(s,X,it=5,step=.9):
        sg=np.where(np.asarray(X)[:,1]<0,-1.,1.); Q=s.toh(np.asarray(X)*np.stack([sg*0+1,sg,sg*0+1],-1)); e=2.0
        for _ in range(it):
            g=np.stack([s.sdq(Q+e*np.eye(3)[i])-s.sdq(Q-e*np.eye(3)[i]) for i in range(3)],-1); g/=np.linalg.norm(g,axis=-1,keepdims=True)+1e-9; Q-=step*np.clip(s.sdq(Q),-14,14)[:,None]*g; Q[:,2]=np.maximum(Q[:,2],0)
        Y=s.tom(Q); Y[:,1]*=sg; return Y
if __name__=='__main__':
    import time; t=time.time(); B=Body(); print(B.F.shape,time.time()-t); from skimage import measure
    V,T,_,_=measure.marching_cubes(B.F,0,spacing=(B.vox,)*3); V+=B.lo; Vm=V*[1,-1,1]; np.savez(paths.WORK+'body0.npz',V=np.r_[V,Vm],T=np.r_[T[:,::-1],T+len(V)]); print(len(V),V.min(0),V.max(0))
