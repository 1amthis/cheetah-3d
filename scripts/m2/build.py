"""cage -> projected cage -> one Catmull-Clark level -> projected fixed mesh, plus eyeballs, claws, teeth, gums, tongue. Writes data/mesh2a.npz"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np, sys, pickle, os
from collections import defaultdict
import scipy.sparse as sp
import shape as sh
from shape import *
import cage as cg
OUT=paths.DATA+'mesh2a.npz'; W=paths.WORK
def subdivide(V,F,A):
    """Catmull-Clark for closed or open quad meshes; A = list of per-vertex attribute arrays, linearly interpolated"""
    n=len(V); e=np.sort(np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2),1); E,inv=np.unique(e,axis=0,return_inverse=True); inv=inv.reshape(-1,4); cnt=np.bincount(inv.ravel(),minlength=len(E)); fc=V[F].mean(1); fp=n+np.arange(len(F)); ep=n+len(F)+np.arange(len(E))
    mid=V[E].mean(1); s=np.zeros((len(E),3)); np.add.at(s,inv.ravel(),np.repeat(fc,4,0)); eb=cnt==1; epos=np.where(eb[:,None],mid,(mid*2+s/np.maximum(cnt,1)[:,None]*2)/4)
    val=np.bincount(F.ravel(),minlength=n); Fs=np.zeros((n,3)); np.add.at(Fs,F.ravel(),np.repeat(fc,4,0)); Q=Fs/np.maximum(val,1)[:,None]; ev=np.bincount(E.ravel(),minlength=n); Rm=np.zeros((n,3)); np.add.at(Rm,E.ravel(),np.repeat(mid,2,0)); Rm/=np.maximum(ev,1)[:,None]; m=np.maximum(ev,1)[:,None]; vp=(Q+2*Rm+(m-3)*V)/m
    bv=np.zeros(n,bool); bv[E[eb].ravel()]=True
    if bv.any(): bs=np.zeros((n,3)); np.add.at(bs,E[eb].ravel(),np.repeat(mid[eb],2,0)); vp[bv]=(V[bv]*2+bs[bv])/4
    V2=np.r_[vp,fc,epos]; F2=np.stack([np.stack([F[:,k],ep[inv[:,k]],fp,ep[inv[:,k-1]]],1) for k in range(4)],1).reshape(-1,4); A2=[np.concatenate([a,a[F].mean(1),a[E].mean(1)]) for a in A]; return V2,F2,A2,(n,len(F),E)
def lap(F,n):
    e=np.unique(np.sort(np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2),1),axis=0); I=np.r_[e[:,0],e[:,1]]; J=np.r_[e[:,1],e[:,0]]; M=sp.csr_matrix((np.ones(len(I)),(I,J)),(n,n)); return sp.diags(1/np.maximum(np.asarray(M.sum(1)).ravel(),1))@M
def fair(V,F,w,La,n):
    for _ in range(n): d=La@V-V; d=d-.5*(La@d); V=V+.6*d*w[:,None]
    return V
def trelax(B,V,La,w,wp,mir,n):
    """tangential relaxation on the distance field"""
    q=np.flatnonzero(w>0); sg=np.where(V[q,1:2]<0,-1.,1.)*np.array([[0,1,0]])+np.array([[1,0,1]])
    for _ in range(n):
        d=(La[q]@V-V[q]); g=B.grad(V[q]*sg)*sg; g[V[q,1]==0,1]=0; d-=(d*g).sum(1,keepdims=True)*g; X=V[q]+.5*d*w[q,None]; X=X*(1-wp[q,None])+B.project(X,2)*wp[q,None]; V=V.copy(); V[q]=X; V=.5*(V+V[mir]*[1,-1,1])
    return V
ss_=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def vnormals(V,F):
    n=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.zeros_like(V); np.add.at(N,F.ravel(),np.repeat(n,4,0)); return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
def cubesphere(n):
    g=np.tan(np.linspace(-np.pi/4,np.pi/4,n+1)); P_={} ; V=[];F=[]
    def vid(p): p=p/np.linalg.norm(p); k=tuple(np.round(p,6)); P_.setdefault(k,len(P_)); (V.append(p) if P_[k]==len(V) else None); return P_[k]
    for a in range(3):
        for s in(-1,1):
            for i in range(n):
                for j in range(n):
                    q=[]
                    for di,dj in((0,0),(1,0),(1,1),(0,1)): p=np.zeros(3); p[a]=s; p[(a+1)%3]=g[i+di]; p[(a+2)%3]=g[j+dj]; q.append(vid(p))
                    F.append(q if s>0 else q[::-1])
    return np.array(V),np.array(F)
def frame(d,up=(0,0,1)): d=np.array(d,float); d/=np.linalg.norm(d); x=np.cross(up,d); x/=np.linalg.norm(x); return np.stack([x,np.cross(d,x),d],1)
def tube(path,ra,rb,n,up=(0,0,1),blunt=.5):
    """closed quad tube along path with elliptical radii; n even; caps are quad strips"""
    path=np.array(path,float); t=np.gradient(path,axis=0); V=[];F=[]
    for p,d,a,b in zip(path,t,ra,rb): R=frame(d,up); an=np.arange(n)*2*np.pi/n; V.append(p+np.outer(np.cos(an)*a,R[:,0])+np.outer(np.sin(an)*b,R[:,1]))
    m=len(path)
    for i in range(m-1):
        for k in range(n): F.append([i*n+k,i*n+(k+1)%n,(i+1)*n+(k+1)%n,(i+1)*n+k])
    for o,rev in((0,True),((m-1)*n,False)):
        for k in range(n//2-1): q=[o+k,o+k+1,o+(n-2-k),o+(n-1-k)]; q=[o+(n-k)%n,o+k+1,o+(n-k-2 if n-k-2>k+1 else n-k-2),o+(n-k-1)] if False else [o+k,o+k+1,o+n-2-k,o+n-1-k]; F.append(q[::-1] if rev else q)
    return np.concatenate(V),np.array(F)
def parts(C):
    """separate solid parts for the left side + midline; list of (name,V,F,mat)"""
    L=[]; c,R=C.eye; Vs,Fs=cubesphere(18); ga=cg.dirs(5,14); a=np.degrees(np.arccos(np.clip(Vs[:,2],-1,1))); r=R*(1+.055*np.exp(-(a/30)**4)); ga_=np.degrees(np.arccos(np.clip(Vs[Fs].mean(1)[:,2],-1,1))); L.append(('eyeL',(Vs*r[:,None])@frame(ga).T+c,Fs,6)); parts.eye=np.degrees(np.arccos(np.clip(Vs[:,2],-1,1)))
    for nm,info in(('f',C.ftoe),('h',C.htoe)):
        for q,(b,fw,lt,ln,hw,sc) in enumerate(info):
            t=np.linspace(0,1,7); d=ln-.0135+.004+np.interp(t,[0,.3,.65,1],[.002,.0096,.0176,.0211]); z=np.interp(t,[0,.25,.6,1],[.0200,.0205,.0150,.0060])*sc; pth=b+fw*d[:,None]+np.array([0,0,1])*z[:,None]; ra=np.interp(t,[0,.3,.7,1],[.0027,.0032,.0024,.0007]); rb=np.interp(t,[0,.3,.7,1],[.0042,.0050,.0037,.0011]); v,f=tube(pth,ra,rb,8); L.append((f'claw{nm}{q}L',v,f,7))
    b,dn=C.dew; t=np.linspace(0,1,6); dn=dn/np.linalg.norm(dn); pth=b+dn*(t*.0125)[:,None]+np.array([-.7,.5,0])*(.0045*t**2)[:,None]; v,f=tube(pth,np.interp(t,[0,.3,1],[.0024,.0028,.001]),np.interp(t,[0,.3,1],[.0034,.0040,.0013]),8,up=(1,0,0)); L.append(('clawdL',v,f,7))
    # teeth: position (s,h,y) o11 px, length, radius, direction
    def tooth(nm,s,h,y,ln,ra,rb,dirn,curve=0.,tp=(.9,1,.7,.18)):
        t=np.linspace(0,1,6); d=np.array(dirn,float); d/=np.linalg.norm(d); p0=hp(s,h,y); pth=p0+d*((t-.25)*ln)[:,None]+np.array([-1,0,0])*(curve*ln*t**2)[:,None]; v,f=tube(pth,ra*np.interp(t,[0,.3,.7,1],tp),rb*np.interp(t,[0,.3,.7,1],tp),8,up=(1,0,0)); L.append((nm,v,f,3))
    tooth('U_canL',66,-34,21,.017,.0035,.0045,(.05,.05,-1),.22); tooth('J_canL',51,-51,14,.0160,.0031,.0040,(.06,.10,1),.20)
    for i,y in enumerate((3.2,9.2,15.2)): tooth(f'U_inc{i}L',44+i*1.5,-35,y,.0065,.0016,.0014,(.1,0,-1)); tooth(f'J_inc{i}L',46+i*1.5,-50,y*.78,.0060,.0015,.0013,(.15,0,1))
    for i,(s,y,ln,rb) in enumerate(((70,29,.009,.0045),(92,34,.0115,.0068))): tooth(f'U_pm{i}L',s,-37,y,ln,.0024,rb,(0,.05,-1),0.,(1,.95,.45,.10)); tooth(f'J_pm{i}L',s+4,-54,y-5,ln*.95,.0022,rb*.9,(0,.05,1),0.,(1,.95,.45,.10))
    # gum arches and tongue (midline, full width)
    for nm,ids,dz in(('U_gum',C.lipU,.0055),('J_gum',C.lipL,-.0040)):
        q=np.array([C.p[k] for k in ids])[1:]; q=q[::1]; n=len(q); w_=np.arange(n)/(n-1); q=q+np.stack([-.0160*w_**2-(.0035 if nm[0]=='J' else 0.),-np.minimum(.0100,q[:,1]*.6),np.full(n,dz)],1); full=np.r_[q[:-1]*[1,-1,1],q[::-1]]; v,f=tube(full,np.full(len(full),.0036),np.full(len(full),.0050),8); L.append((nm,v,f,4))
    q=np.linspace(0,1,12); s=np.interp(q,[0,1],[48,172]); h=np.interp(q,[0,.25,.7,1],[-52,-47,-44,-52]); v,f=tube(np.array([hp(a,b,0) for a,b in zip(s,h)]),np.interp(q,[0,.08,.3,1],[.006,.0125,.0175,.0160]),np.interp(q,[0,.1,.4,1],[.0026,.0052,.0080,.0095]),12); L.append(('J_tongue',v,f,4)); return L
def pawfield(I,X):
    """smooth union of the four toes (left side): each a chain of spheres stretched 1.3x in height, cut by the ground"""
    Zs=1.3; out=None; Y=X*[1,1,1/Zs]
    for n,(b,fw,lt,ln,hw,sc) in enumerate(I):
        o=n in(0,3); g=.95 if o else 1.; ch=[(-.42,.0330,.0092),(.08,.0296,.0106),(.42,.0242,.0114),(.74,.0158,.0108),(.90,.0122,.0092)]; P_=[(b+fw*(ln*d+.004)+[0,0,z*sc*(.93 if o else 1)],r*1.07*g*hw/.0085) for d,z,r in ch]; d_=None
        for (p,r),(q,s_) in zip(P_[:-1],P_[1:]): e=capsule(Y,p*[1,1,1/Zs],q*[1,1,1/Zs],r,s_); d_=e if d_ is None else np.minimum(d_,e)
        dc=ln-.0135+.004; sh_=capsule(X,b+fw*(dc-.004)+[0,0,.0208*sc],b+fw*(dc+.0085)+[0,0,.0202*sc],.0050,.0042); d_=smin(d_,sh_,.003)            # hood of skin over the claw root
        kb=np.interp((X-b)@fw/ln,[.1,.55,.95],[.0190,.0135,.0065]); out=d_ if out is None else np.where(True,smin(out,d_,kb),0)
    for n in range(3):          # webbing between the toes, so they read as one paw with creases
        A_,B_=I[n],I[n+1]; m=(np.array(A_[0])+B_[0])/2; fw=(np.array(A_[1])+B_[1])/2; fw/=np.linalg.norm(fw); ln=min(A_[3],B_[3]); sc=A_[5]; P_=[(m+fw*(ln*d+.003)+[0,0,z*sc],r) for d,z,r in ((-.35,.0265,.0100),(.10,.0225,.0098),(.42,.0165,.0080),(.62,.0120,.0055))]
        for (p,r),(q,s_) in zip(P_[:-1],P_[1:]): out=smin(out,capsule(X,p,q,r,s_),.0050)
    return np.maximum(out,.0004-X[:,2])
def shapepaws(C,V,F,tag,La,mir):
    n=len(V)
    for I,nm in((C.ftoe,'fore'),(C.htoe,'hind')):
        w=((tag==nm+'toe')&(V[:,1]>=0)).astype(float); w0=w.copy(); near=(tag==nm)&(V[:,1]>0)&(V[:,2]<.056)
        for _ in range(3): w=np.maximum(w0,(La@w)*(near|(w0>0)))
        q=np.flatnonzero(w>0); f=lambda X:pawfield(I,X); e=.0008
        for it in range(14):
            X=V[q]; g=np.stack([f(X+e*np.eye(3)[i])-f(X-e*np.eye(3)[i]) for i in range(3)],-1); g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9; d=(La[q]@V-X); d-=(d*g).sum(1,keepdims=True)*g; X=X+.5*d*w[q,None]-(.8*np.clip(f(X),-.004,.004))[:,None]*g*w[q,None]; V=V.copy(); V[q]=X; L=V[:,1]>0; V[mir[L]]=V[L]*[1,-1,1]
        b=(tag==nm+'toe').astype(float)
        for _ in range(5): b=.5*b+.5*(La@b)
        w=np.clip(4*b*(1-b)*1.3,0,1)*np.isin(tag,[nm,nm+'toe'])*np.clip((V[:,2]-.012)/.012,0,1)          # no ledge where the toes leave the back of the paw
        for _ in range(9): V=V+.6*(La@V-V)*w[:,None]
        w=.5*(tag==nm)*np.clip((V[:,2]+.001)/.006,0,1)*np.clip((.085-V[:,2])/.03,0,1)               # round the heel
        for _ in range(16): V=V+(La@V-V)*w[:,None]
    return V
LEATHER=np.array([(0,7.6),(8,8.4),(15,8.2),(20,6.6),(24.5,3.6),(27.5,0),(27.5,-5),(25,-9.5),(20.5,-14),(15,-18.2),(10,-22),(6,-25),(2.5,-27),(0,-27.5),(-10,-27.5),(-10,7.6)],float)     # nose leather from the front, (y,h) head px, traced on o207 and n614
LSIDE=np.array([(-20,11),(6,8.4),(16,5.6),(26,1.4),(33,-3),(36.5,-7),(35.5,-12),(31,-17),(25,-23),(20,-29),(-20,-40)],float)     # and from the side, (s,h), traced on o11 and o270
LIDOUT=np.array([(-25,10),(-18,19),(-8,24),(6,27.5),(24,29.5),(43,30),(62,28.5),(80,25.5),(104,20),(92,15),(80,8),(68,-2),(53,-11),(37,-19),(20,-24),(6,-25.5),(-4,-25),(-12,-23.5),(-22,-19),(-30,-8),(-32,2)],float)     # outer edge of the black lid rim, degrees (lateral, up) from the eyeball centre, mean of four eyes in o207 and n614
def sdpoly(q,P_):
    d=np.full(len(q),1e9); ins=np.zeros(len(q),bool)
    for a,b in zip(P_,np.roll(P_,-1,0)):
        ab=b-a; t=np.clip((q-a)@ab/(ab@ab),0,1); d=np.minimum(d,np.linalg.norm(q-a-t[:,None]*ab,axis=1)); c=(a[1]>q[:,1])!=(b[1]>q[:,1]); ins^=c&(q[:,0]<(b[0]-a[0])*(q[:,1]-a[1])/(b[1]-a[1]+1e-12)+a[0])
    return np.where(ins,-d,d)
def capsule(X,a,b,ra,rb): a,b=np.array(a,float),np.array(b,float); t=np.clip((X-a)@(b-a)/((b-a)@(b-a)),0,1); return np.linalg.norm(X-a-t[:,None]*(b-a),axis=1)-(ra+(rb-ra)*t)
def skin_dark(C,V,tag,new):
    """bare black skin (nose leather, lid rims with both canthi) as a signed distance in head px, 0.5 at the edge; left unclamped so it interpolates to a clean line"""
    Q=Face.toh(V); Q[:,2]=np.abs(Q[:,2]); hd=np.isin(tag,['nose','head','lid','lidin']); sd=np.full(len(V),30.); f=hd&(Q[:,0]<46); sd[f]=np.minimum(np.maximum(sdpoly(Q[f][:,[2,1]],LEATHER),sdpoly(Q[f][:,[0,1]],LSIDE)),capsule(np.c_[Q[f][:,[2,1]],Q[f][:,0]*0],(0,-24,0),(0,-38,0),1.5,1.0))
    mg=Q[np.array([new[k] for k in C.margin])]; t=np.arange(17.); L=CubicSpline(t,np.r_[mg,mg[:1]],axis=0,bc_type='periodic')(np.linspace(0,16,161)); e=np.isin(tag,['lid','lidin','head'])&(np.linalg.norm(Q-Face.toh(C.eye[0][None])*[1,1,1],axis=1)<52)
    from scipy.spatial import cKDTree
    X=Q[e]; ci=L[L[:,2].argmin()]; o=X-Face.toh(C.eye[0][None])[0]; o=np.stack([-o[:,0],o[:,2],o[:,1]],1); o/=np.linalg.norm(o,axis=1,keepdims=True); d=sdpoly(np.stack([np.degrees(np.arctan2(o[:,1],o[:,0])),np.degrees(np.arcsin(np.clip(o[:,2],-1,1)))],1),LIDOUT)*.44; dm=cKDTree(L).query(X)[0]; d=np.minimum(np.maximum(d,dm-13),dm-1.0); d=np.minimum(d,capsule(X,ci+[0,-1,0],ci+[-4,-13,-2.5],2.4,3.2)); sd[e]=np.minimum(sd[e],d); sd[tag=='lidin']=-6; return .5-sd/2.2
# profile of the forehead, brow, stop and bridge, read off o11, n618, o47 and n151 in head pixels: how far behind the nose tip the skin lies at each height (rows) and distance from the midline (columns)
PRY=np.array([0,8,16,24,32,40,50,60,72.])
PRH=np.array([6,14,22,30,38,46,54,62,70,78,86,94,102,110,118,126,134,142.])
PRS=np.array([[8,9,15,30,47,64,93,110,125],[18,19,23,37,53,69,96,111,126],[29,30,34,45,60,79,99,111,126],[40,41,45,56,69,85,100,109,124],[51,52,56,67,79,92,99,104,122],[61,62,66,77,89,96,101,106,122],[71,72,76,86,97,101,104,109,124],[80,81,84,92,102,105,106,109,126],
 [88,89,91,95,100,104,107,111,130],[90,90,90,90,90,95,107,112,134],[89,89,88,86,84,85,100,112,134],[92,92,91,89,88,90,99,112,134],[93,93,93,93,94,97,106,118,138],[96,96,97,98,100,104,114,124,144],[101,101,102,104,107,113,124,134,152],[110,110,111,113,117,123,135,146,164],[123,123,124,126,130,136,147,159,176],[142,142,143,146,150,156,166,178,192.]])
# muzzle outline from the side, bare skin, read off n151, o47 and n618 through their fitted cameras and laid on the model's eye: height, distance behind the first nose tip
SHORT=.21; SIL=np.array([(-78,68),(-72,57),(-66,49),(-58,42),(-50,37),(-42,34),(-34,32.5),(-26,31),(-20,28),(-14,23),(-6,18.5),(2,17),(8,20),(16,27),(24,35)],float); CHIN=np.array([(40,-66),(56,-74),(72,-79),(92,-81),(112,-81.5),(135,-82.5),(155,-85)],float)
def muzzle(VV,n2,tag2,La2,mir2):
    """blunt, upright front of the lips and a deeper chin"""
    skin=np.zeros(len(VV),bool); skin[:n2]=np.isin(tag2,['head','nose','lip','mouth']); out=np.zeros(len(VV),bool); out[:n2]=np.isin(tag2,['head','nose','lip'])
    for it in range(4):
        Q=Face.toh(VV); a=out&(np.abs(Q[:,2])<44)&(Q[:,0]<110); hs=np.arange(-76,26,4.); sil=np.array([Q[a&(np.abs(Q[:,1]-h)<4),0].min() for h in hs]); d=np.interp(hs,SIL[:,0],SIL[:,1])-sil; d*=ss_((26-hs)/12); d=np.convolve(np.pad(d,2,mode='edge'),[.1,.2,.4,.2,.1],'valid')
        w=skin*ss_((100-Q[:,0])/62)*ss_((66-np.abs(Q[:,2]))/32); Q[:,0]+=np.interp(Q[:,1],hs,d,left=d[0],right=0)*w; VV=np.where((w>0)[:,None],Face.tom(Q),VV)
        Q=Face.toh(VV); a=out&(np.abs(Q[:,2])<16)&(Q[:,1]<-40); ss=np.arange(48,160,8.); bot=np.array([Q[a&(np.abs(Q[:,0]-s)<7),1].min() for s in ss]); d=np.minimum(0,np.interp(ss,CHIN[:,0],CHIN[:,1])-bot); d=np.convolve(np.pad(d,2,mode='edge'),[.1,.2,.4,.2,.1],'valid')
        w=out*ss_((-46-Q[:,1])/22)*ss_((70-np.abs(Q[:,2]))/34)*ss_((Q[:,0]-34)/20)*ss_((178-Q[:,0])/40); Q[:,1]+=np.interp(Q[:,0],ss,d,left=0,right=d[-1])*w; VV=np.where((w>0)[:,None],Face.tom(Q),VV)
    Y=VV[:n2]; Q=Face.toh(Y); w=(np.isin(tag2,['head'])*ss_((-52-Q[:,1])/8)*ss_((150-Q[:,0])/30)*ss_((60-np.abs(Q[:,2]))/20))[:,None]
    for _ in range(4): Y=Y+.4*w*(La2@Y-Y)
    VV=VV.copy(); VV[:n2]=.5*(Y+Y[mir2]*[1,-1,1]); return VV
def stop(VV,FF,n2,tag2,La2,mir2,C):
    from scipy.interpolate import RegularGridInterpolator as RG
    q=Face.toh(VV); d=np.clip(100-q[:,0],0,None); hd=(q[:,0]<100)&(np.abs(VV[:,1])<.09)&(q[:,1]>-150); q[hd,0]+=(SHORT*d*d/(d+25))[hd]; VV=np.where(hd[:,None],Face.tom(q),VV)       # muzzle shorter (all parts of it, teeth too): eye to nose tip measured in n151, o47 and n618
    X=VV[:n2]; Q=Face.toh(X); f=RG((PRH,PRY),PRS,bounds_error=False,fill_value=None); h=np.clip(Q[:,1],6,142); y=np.clip(np.abs(Q[:,2]),0,72); T=f(np.stack([h,y],1)); ec=Face.toh(C.eye[0][None])[0]; de=np.linalg.norm(np.stack([Q[:,0],Q[:,1],np.abs(Q[:,2])],1)-ec,axis=1)
    w=np.isin(tag2,['head','nose']).astype(float)*ss_((Q[:,1]-1)/9)*ss_((156-Q[:,1])/16)*ss_((74-np.abs(Q[:,2]))/22)*ss_((de-29)/13); k=2.5; dl=k*np.logaddexp(0,(T-Q[:,0])/k)-k*np.log(2)*np.exp(-((T-Q[:,0])/6)**2); dl=np.clip(dl,0,60)*w
    for _ in range(3): dl=.5*dl+.5*(La2@dl)*(w>0)
    Y=Q.copy(); Y[:,0]+=dl; Y=Face.tom(Y); m=np.maximum(ss_(dl/5)*w,.8*np.isin(tag2,['head'])*np.exp(-((Q[:,1]-146)/12)**2-((Q[:,0]-140)/34)**2))[:,None]
    for _ in range(7): Y=Y+.45*m*(La2@Y-Y)
    qc=Face.toh(Y); mc=(ss_((-47-qc[:,1])/7)*ss_((64-np.abs(qc[:,2]))/22)*ss_((84-qc[:,0])/18)*np.isin(tag2,['head','nose']))[:,None]
    qb=Face.toh(Y); g=np.exp(-((qb[:,1]+66)/24)**2-((qb[:,0]-54)/28)**2)*ss_((58-np.abs(qb[:,2]))/34)*np.isin(tag2,['head','lip']); qb[:,0]-=8.5*g; qb[:,1]-=2*g; Y=np.where((g>1e-3)[:,None],Face.tom(qb),Y); dl=np.maximum(dl,g)      # chin: fuller and rounder in profile (o47, n151)
    for _ in range(16): Y=Y+.5*mc*(La2@Y-Y)      # chin front: round, no flat facet
    dl=np.maximum(dl,mc[:,0]); qt=Face.toh(VV[n2:]); t=(np.abs(qt[:,2])>10)&(np.abs(qt[:,2])<30)&(qt[:,1]<-14)&(qt[:,0]<90); qt[t,2]*=.88; qt[t&(qt[:,0]>54)&(qt[:,1]>-34),1]+=3; VV=VV.copy(); VV[n2:]=np.where(t[:,None],Face.tom(qt),VV[n2:])
    Y=.5*(Y+Y[mir2]*[1,-1,1]); VV[:n2]=np.where((dl>1e-3)[:,None]|(m>1e-3),Y,X); return VV
def make(verbose=True,body=None):
    fc=Face(); C=cg.build(face=fc); V,F,tag,uv,mir,ft,side,new,bad,vol=cg.finish(C); n=len(V); B=body or Body.cached(); C.new=new
    # projection weight: trunk and legs above the paws
    wb=np.zeros(n); u=uv[:,0]; isb=tag=='body'; wb[isb]=np.clip((u[isb]-17)/2,0,1)*np.clip((40.2-u[isb])/.9,0,1); z=V[:,2]; x=V[:,0]
    f_=tag=='fore'; wb[f_]=np.clip((z[f_]-.075)/.03,0,1); h_=tag=='hind'; wb[h_]=np.clip((z[h_]-.085)/.03,0,1)
    wh=(tag=='head')*np.clip((u-.2)/1.6,0,1)*np.clip((17.4-u)/2,0,1)
    wb[tag=='rump']=1; tl_=tag=='tail'; wb[tl_]=np.clip((.17-u[tl_])/.06,0,1); m=wb>0; La=lap(F,n)
    px=577-V[:,0]/K; rw=np.where((tag=='rump')|((tag=='body')&(u>38.2))|((tag=='tail')&(u<.05)),1.,0.); rw=np.clip(rw+.5*(La@rw),0,1)
    for it in range(16):
        N=vnormals(V,F)
        for _ in range(3): N=N+La@N; N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
        t=B.ray(V[m],N[m],.045 if it<8 else .02); bad_=np.isnan(t); st=np.zeros(n); st[m]=np.where(bad_,0,t)*(.5 if it<8 else .9); ok=np.zeros(n); ok[m]=~bad_
        if it<8: sm=(La@(st*ok)*4+st*ok)/(La@ok*4+ok+1e-9); st=np.where(wb>0,sm,0)          # early steps are shared with the neighbours so no vertex dives alone
        V=V+N*(st*wb)[:,None]; N=vnormals(V,F); d=La@V-V; d-=(d*N).sum(1,keepdims=True)*N; V+=.5*d*wb[:,None]*(wb>.3)[:,None]; V[side==0,1]=0; V=.5*(V+V[mir]*[1,-1,1])
    V[m]=V[m]*(1-wb[m,None])+B.project(V[m],2)*wb[m,None]; 
    dc=np.hypot(577-V[:,0]/K-782,565-V[:,2]/K-280); rr=np.clip((82-dc)/30,0,1)*((tag!='tail')|(u<.15))
    V=trelax(B,V,La,rr,wb,mir,60)
    cageV,cageF=V.copy(),F.copy()
    old=np.flatnonzero(np.isin(np.arange(len(C.p)),np.array(C.f).ravel())); nh=len(old); aux=np.zeros((n,9)); aux[:,1]=-1
    for q in range(nh):
        o=int(old[q]); aux[q,0]=C.lid.get(o,0); aux[q,1]=C.jaw.get(o,-1); aux[q,2]=C.earw.get(o,0); aux[q,8]=o in C.leather
        if o in C.toe: aux[q,4+C.toe[o][0]]=C.toe[o][1]
    aux[:,3]=aux[:,1]>=0; other=side<0; aux[other]=aux[mir[other]]
    tg=np.unique(tag); onehot=(tag[:,None]==tg[None]).astype(float); fmat=np.where(ft=='mouth',4,np.where(ft=='lips',2,0))
    V2,F2,(wb2,oh,sd,uv2,wh2,rr2,ax2,sd2),(n0,nf,E)=subdivide(V,F,[wb,onehot,(side==0).astype(float),uv,wh,rr,aux,side.astype(float)]); fm=np.repeat(fmat,4); F2=F2.reshape(-1,4)
    from scipy.spatial import cKDTree
    n2=len(V2); hf=nf//2; em=np.sort(mir[E],1); lut={tuple(e):i for i,e in enumerate(E.tolist())}; mir2=np.r_[mir,n0+np.r_[np.arange(hf)+hf,np.arange(hf)],n0+nf+np.array([lut[tuple(e)] for e in em.tolist()])]; assert (mir2[mir2]==np.arange(n2)).all(); mm=wb2>0; mh=wh2>0; La2=lap(F2,n2)
    for it in range(4):
        V2[mh]=V2[mh]*(1-wh2[mh,None])+fc.project(V2[mh],2)*wh2[mh,None]; V2[mm]=V2[mm]*(1-wb2[mm,None])+B.project(V2[mm],2)*wb2[mm,None]; N=vnormals(V2,F2); d=La2@V2-V2; d-=(d*N).sum(1,keepdims=True)*N; V2+=.3*d*np.maximum(wb2,wh2)[:,None]; V2=.5*(V2+V2[mir2]*[1,-1,1])
    V2+=(.35*(La2@V2-V2))*((wb2>.5)|(wh2>.5))[:,None]; V2=.5*(V2+V2[mir2]*[1,-1,1]); tag2=tg[oh.argmax(1)]
    # ears: fillet where the back of the ear leaves the skull, and an even skin over the cup
    we=np.isin(tag2,['ear','earin']).astype(float); wr=(tag2=='ear')*1.
    for _ in range(6): we=.5*we+.5*(La2@we)
    wf=np.clip(4*we*(1-we),0,1)*np.isin(tag2,['ear','head'])*(Face.toh(V2)[:,0]>262)
    for _ in range(14): V2=V2+.6*(La2@V2-V2)*wf[:,None]
    wi=(tag2=='earin')*1.
    for _ in range(4): V2=V2+.5*(La2@V2-V2)*wi[:,None]
    # chin fairing, tail-root relax
    Q=Face.toh(V2); wc=np.clip((-50-Q[:,1])/8,0,1)*np.clip((95-Q[:,0])/20,0,1)*np.isin(tag2,['head','nose']); 
    for _ in range(14): V2=V2+.6*(La2@V2-V2)*wc[:,None]
    V2=trelax(B,V2,La2,rr2,wb2,mir2,20)
    V2=.5*(V2+V2[mir2]*[1,-1,1])
    # croup, tail head, hamstrings and tail: volume-keeping fairing, so the back line has no kink where slices, lofts and tail rings meet
    pxy=np.stack([577-V2[:,0]/K,565-V2[:,2]/K],1); sg=lambda a,b:np.linalg.norm(pxy-np.array(a,float)-np.clip((pxy-np.array(a,float))@(np.array(b,float)-a)/((np.array(b,float)-a)@(np.array(b,float)-a)),0,1)[:,None]*(np.array(b,float)-a),axis=1)
    rf=np.minimum.reduce([sg((735,196),(792,216)),sg((792,216),(808,300)),sg((790,262),(752,372))]); mf=np.where(tag2=='tail',1.,ss_((52-rf)/26))*np.isin(tag2,['body','rump','tail','hind'])*np.where((tag2=='hind'),ss_((400-pxy[:,1])/40),1)
    for _ in range(45): V2=V2+(.55*mf)[:,None]*(La2@V2-V2); V2=V2-(.575*mf)[:,None]*(La2@V2-V2)
    V2=.5*(V2+V2[mir2]*[1,-1,1])
    V2=shapepaws(C,V2,F2,tag2,La2,mir2)
    # paw pads: the sole between the pads is pulled up, so the pads stand out; `pad` marks them for the coat
    pad=np.zeros(len(V2)); dp=np.full(len(V2),9.); X=V2*np.where(V2[:,1:2]<0,[1,-1,1],[1,1,1]); N=vnormals(V2,F2); foot=np.isin(tag2,['fore','hind','foretoe','hindtoe'])&(X[:,2]<.04); mp=np.zeros(len(V2))
    for I,wd,fx in((C.ftoe,.0325,1.),(C.htoe,.0300,1.)):
        near=np.hypot(X[:,0]-I[1][0][0],X[:,1]-.0485)<.09; best=np.full(len(V2),9.)
        for b,fw,lt,ln,hw,sc in I: q=X-b; best=np.minimum(best,np.hypot((q@fw-ln*.60)/(ln*.36),(q@lt)/(hw*.80)))
        c=np.mean([t[0] for t in I],0); q=X-c; a=np.clip(np.abs(q[:,1])/(wd*.80),0,1.4); r_=np.hypot((q[:,0]+.0165+.008*a**2)/.0155,q[:,1]/(wd*.88)); best=np.minimum(best,r_); mp=np.where(near&foot,np.maximum(mp,ss_(1.45-r_)),mp)
        pad=np.where(near&foot,np.maximum(pad,np.clip((1.12-best)/.24,0,1)),pad); dp=np.where(near&foot,np.minimum(dp,best-1),dp)
    und=np.clip(-N[:,2]*2,0,1); V2[:,2]-=mp*und*np.maximum(0,V2[:,2]-.0012)*.9; X[:,2]=V2[:,2]
    dn=foot*np.clip(-N[:,2]*1.6,0,1)*np.clip((.026-X[:,2])/.012,0,1); pad=pad*np.clip(-N[:,2]*2,0,1); V2[:,2]+=.0026*dn*(1-pad); V2=.5*(V2+V2[mir2]*[1,-1,1])
    # nose leather: nostril dents, philtrum, material
    Q=Face.toh(V2); ya=np.abs(Q[:,2]); sgn=np.sign(V2[:,1]); front=Q[:,0]<44; path=np.array([(4,-12,9),(5,-9,15),(12,-4,20),(26,1,23)],float)
    dd=np.full(len(Q),99.); 
    for a,b in zip(path[:-1],path[1:]): qq=np.stack([Q[:,0],Q[:,1],ya],1)-a; ab=b-a; t=np.clip(qq@ab/(ab@ab),0,1); dd=np.minimum(dd,np.linalg.norm(qq-t[:,None]*ab,axis=1))
    g=0*dd; g2=3.4*np.exp(-(Q[:,2]/3.0)**2)*np.clip((-20-Q[:,1])/5,0,1)*np.clip((Q[:,1]+39)/4,0,1)*front; Q[:,0]+=g*.7+g2; Q[:,2]-=sgn*g*.55; Q[:,1]-=.3*g; V2=np.where(front[:,None],Face.tom(Q),V2); V2=.5*(V2+V2[mir2]*[1,-1,1])
    dark=skin_dark(C,V2,tag2,new)
    ps=pad.copy()
    for _ in range(2): ps=.5*ps+.5*(La2@ps)
    pad=ss_((ps-.25)/.45); dark=np.maximum(dark,np.minimum(.5-dp/.22,np.clip(-N[:,2]*4-.6,-1,2)))
    PV=[V2];PF=[F2];PM=[fm];names=[('skin',0,n2)]; off=n2
    for nm,v,f,mt in parts(C):
        S_=[(nm,v,f)] if not nm.endswith('L') else [(nm,v,f),(nm[:-1]+'R',v*[1,-1,1],f[:,::-1])]
        for a,b,c in S_: PV.append(b);PF.append(c+off);PM.append(np.full(len(c),mt) if np.ndim(mt)==0 else mt); names.append((a,off,len(b))); off+=len(b)
    VV=np.concatenate(PV);FF=np.concatenate(PF);MM=np.concatenate(PM)
    dk=np.r_[dark,np.zeros(len(VV)-n2)]
    for a,b,c in names:
        if a.startswith('eye'): ea=parts.eye; dk[b:b+c]=np.maximum((9-ea)/3+.5,(ea-44)/5+.5)
    # chin: a little shallower and narrower than the first trace (n614, o207 from the front)
    qv=Face.toh(VV); w_=ss_((-43-qv[:,1])/12)*ss_((135-qv[:,0])/45)*(qv[:,1]>-115)*(np.abs(qv[:,2])<75); qv[:,1]+=(-43-qv[:,1])*.15*w_; qv[:,2]*=1+.10*w_*(qv[:,1]<-43); VV=np.where((w_>0)[:,None],Face.tom(qv),VV)
    # cheek ruff: 6 mm of fur outside the first outline on each side (n614, n501, between those and the narrower o207)
    qv=Face.toh(VV); isn=np.zeros(len(VV),bool); isn[:n2]=True; hd_=isn&np.isin(np.r_[tag2,np.full(len(VV)-len(tag2),'x')],['head','body']); qv[:,2]+=np.sign(qv[:,2])*9.5*hd_*np.exp(-((qv[:,0]-208)/40)**2-((qv[:,1]+4)/44)**2)*ss_((np.abs(qv[:,2])-50)/25); VV=np.where(hd_[:,None],Face.tom(qv),VV)
    # upper temples fill the corner between brow and ear (o207, n614), and the muzzle is narrower at the mouth corners: the lower ends of the tear lines are .87 eye distances apart in the photos
    qv=Face.toh(VV); g_=np.exp(-((qv[:,0]-188)/46)**2-((qv[:,1]-104)/34)**2)*ss_((np.abs(qv[:,2])-28)/30)*hd_; qv[:,2]+=np.sign(qv[:,2])*12*g_; qv[:,1]+=3*g_; w_=np.exp(-((qv[:,0]-80)/36)**2)*ss_((10-qv[:,1])/30)*ss_((qv[:,1]+100)/30)*(np.abs(qv[:,2])<85); qv[:,2]*=1-.15*w_*(1-.65*ss_((-44-qv[:,1])/16)); u_=ss_((122-qv[:,0])/45)*(qv[:,1]<-26)*ss_((qv[:,1]+135)/30)*(np.abs(qv[:,2])<85); qv[:,1]+=(-26-qv[:,1])*.09*u_; w_=np.maximum(w_,u_); n_=np.exp(-((qv[:,0]-4)/24)**2)*ss_((22-qv[:,1])/14)*ss_((qv[:,1]+40)/14)*np.isin(np.r_[tag2,np.full(len(VV)-len(tag2),'x')],['head','nose']); qv[:,2]*=1-.10*n_; qv[:,1]+=(-9-qv[:,1])*.07*n_; VV=np.where((g_+w_+n_>0)[:,None],Face.tom(qv),VV)
    # chin from the front: photos show only 15 to 20 px of chin under the lips (n614, o46), set back behind the pads, and a lip line that levels off
    qv=Face.toh(VV); low=(qv[:,1]<-39)&(qv[:,1]>-135)&(np.abs(qv[:,2])<62)&(qv[:,0]<135); f_=np.interp(qv[:,0],[20,52,112,135],[.96,.96,1,1]); dh=np.clip(-39-qv[:,1],0,None); sf=np.where(dh<44,f_*dh,f_*44+(dh-44)*np.interp(dh,[44,96],[1,1])); fade=1-ss_((dh-44)/52); nh=-39-(sf*fade+dh*(1-fade)); back=2*ss_(dh/14)*ss_((70-qv[:,0])/40)*fade; nw=1-.20*ss_(dh/16)*ss_((95-qv[:,0])/45)*fade
    qv[:,1]=np.where(low,nh,qv[:,1]); qv[:,0]+=np.where(low,back,0); qv[:,2]*=np.where(low,nw,1); VV=np.where(low[:,None],Face.tom(qv),VV)
    qv=Face.toh(VV); w_l=np.exp(-((qv[:,0]-46)/17)**2-((qv[:,1]+52)/13)**2)*ss_((np.abs(qv[:,2])-10)/16); qv[:,1]+=5.*w_l; VV=np.where((w_l>1e-3)[:,None],Face.tom(qv),VV)      # the lip line drops from the centre, then levels off (n614, o207)
    Vp=VV.copy(); VV=muzzle(stop(VV,FF,n2,tag2,La2,mir2,C),n2,tag2,La2,mir2)
    ec,ER=C.eye; toes=np.array([[np.r_[b,fw,lt,ln] for b,fw,lt,ln,hw,sc in I] for I in(C.ftoe,C.htoe)]); np.savez(OUT,lidang=np.array(C.lidang),lidax=C.lidax,aux=ax2,side=sd2,eyec=ec,eyeR=ER,earc=C.ear[0],toes=toes,dew=C.dew[0],V=VV,Vp=Vp,F=FF,mat=MM,nskin=n2,tag=tag2,uv=uv2,mir=mir2,pad=pad,dark=dk,cageV=cageV,cageF=cageF,names=np.array([f'{a}|{b}|{c}' for a,b,c in names]))
    if verbose: print('cage',len(cageV),'verts',len(cageF),'quads; skin',n2,'verts',len(F2),'quads; all parts',len(VV),'verts',len(FF),'quads')
    return C
if __name__=='__main__': make()
