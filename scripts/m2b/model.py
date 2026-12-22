"""Everything both renderers share: posed skin under the coat, eyes with a separate cornea, whiskers, rigid parts."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np,json
import rig as RG; from rig import Rig,fk,IX,ORDER; import cage as cg; from build import cubesphere,vnormals,lap; from shape import *
D=paths.DATA; Z=np.load(D+'mesh2a.npz',allow_pickle=True); NS=int(Z['nskin']); V0=Z['V']; F0=Z['F']; FS=F0[(F0<NS).all(1)]; TAG=Z['tag']; MAT=Z['mat']; FUR=np.load(D+'fur2b.npz'); NAMES=[(a.split('|')[0],int(a.split('|')[1]),int(a.split('|')[2])) for a in Z['names']]
EC=Z['eyec']; ER=float(Z['eyeR']); GAZE=(14,14); IRIS=55.
def eyes():
    """left eye: inner globe with a set-back iris, and a clear cornea. returns (V,F,polar uv) for each"""
    Vs,Fs=cubesphere(22); a=np.degrees(np.arccos(np.clip(Vs[:,2],-1,1))); R=ER; zr=np.cos(np.radians(IRIS))*R; rho=np.clip(np.tan(np.radians(np.minimum(a,60)))/np.tan(np.radians(IRIS)),0,1); G=cg.dirs(*GAZE); from build import frame
    up=np.array([0,0,1.]); z=G/np.linalg.norm(G); x=np.cross(up,z); x/=np.linalg.norm(x); y=np.cross(z,x); fr=np.stack([x,y,z],1)
    I=Vs*R; k=a<IRIS; ph=np.arctan2(Vs[:,1],Vs[:,0]); rr=rho*np.sin(np.radians(IRIS))*R; I[k]=np.stack([np.cos(ph[k])*rr[k],np.sin(ph[k])*rr[k],.28*(zr+.0021*(1-rho[k]**2))+.72*(np.sqrt(np.clip(R*R-rr[k]**2,0,None))-.0006)],1)      # domed: refraction in the cornea lifts the real iris forward, so it stays visible from the side (o11)
    rad=np.where(k,rho,1+(a-IRIS)/40); uv=.5+np.stack([np.cos(ph),np.sin(ph)],1)*(np.minimum(rad,1.95)*.25)[:,None]
    C=Vs*(R*(1.006+.062*np.exp(-(a/44)**3)))[:,None]; ft=a[Fs].max(1)<80; return (I@fr.T+EC,Fs,uv),(C@fr.T+EC,Fs[ft],uv)
def outside(P_,T,N):
    """is each point outside the resting skin? side of the nearest skin point, by its normal"""
    d,i=T.query(P_); return ((P_-V0[i])*N[i]).sum(1)>-.0004
def whiskers():
    """(points in rest pose, root radius) for both sides: rows on the pad in front of the tear line, a few long hairs over the eye, and the white brow hairs that hang over the upper lid (o46).
    A hair that would cross the skin is turned outwards until it does not."""
    from field import N; from scipy.spatial import cKDTree; T=cKDTree(V0[:NS]); out=[]; jaw=np.load(D+'weights2a.npz')['W'][:NS][:,IX['jaw']]
    ok=np.flatnonzero(np.isin(TAG,['head','nose','lip'])&(jaw<.25)); Tu=cKDTree(V0[ok]); bad=0
    def grow(p,n,d,L,b,r,k=9):
        nonlocal bad
        t=np.linspace(0,1,k)[:,None]; d=d/np.linalg.norm(d)
        for it in range(14):
            C_=p-n*.001+d*L*t+b*L*t**2*.55; lo=Face.tom(np.array([[0,-62.,0]]))[0,2]      # tips stay above the bottom of the chin
            if C_[-1,2]<lo-.010: return
            if C_[-1,2]<lo: C_[:,2]+=(lo-C_[-1,2])*t[:,0]**1.6
            if outside(C_[2:],T,N).all(): break
            d=d+n*.16+np.array([0,.10*np.sign(p[1]),.03]); d/=np.linalg.norm(d); b=b*.88
        else: bad+=1; return
        out.append((C_,r))
    for sg,seed in((1,3),(-1,8)):
        R=np.random.RandomState(seed)
        for r in range(5):
            for c in range((4,5,5,5,4)[r]):
                s=27+c*8.4+r*2.6+R.randn()*1.1; h=-10-r*5.4-c*1.5+R.randn()*.6; y=22+c*4.6; i=ok[Tu.query(Face.tom(np.array([[s,h,sg*y]]))[0])[1]]; p=V0[i]; n=N[i]*[1,1,.35]; n=n/np.linalg.norm(n)
                L=np.interp(c,[0,1,2,3,4],[.030,.050,.070,.082,.074])*R.uniform(.75,1.2); d=n*.60+np.array([-.46-.10*c,.55*sg,.22-.08*r+R.randn()*.07]); b=np.array([-.46,-.06*sg,-.15-.015*r+R.randn()*.06]); grow(p,n,d,L,b,.00034*R.uniform(.7,1.05)*(.75 if c==0 else 1))
        for k in range(4): s,h,y=98+k*7,98+k*1.5,42+k*4; i=T.query(Face.tom(np.array([[s,h,sg*y]]))[0])[1]; p=V0[i]; n=N[i]; grow(p,n,n*.8+np.array([.05,0,.55]),.030*R.uniform(.7,1.2),np.array([-.25,.12*sg,-.1]),.00012)
        for k in range(80):          # brow hairs: roots in a band over the upper lid, pointing out, down and forward over the lid edge
            la=R.uniform(4,82); up=np.interp(la,[-10,6,24,43,62,84],[22,25,27,27.5,25,20])+R.uniform(3,15); dr=cg.dirs(la,up).ravel()*[1,sg,1]; i=T.query(EC*[1,sg,1]+dr*ER*1.12)[1]; n=N[i]; p=EC*[1,sg,1]+dr*np.linalg.norm(V0[i]-EC*[1,sg,1]); p=p-n*((p-V0[i])@n); dn=np.array([0,0,-1.])+n*n[2]; dn/=np.linalg.norm(dn)+1e-9; lt=np.array([-dr[1]*sg,dr[0]*sg,0]); lt/=np.linalg.norm(lt)
            L=R.uniform(.0045,.0095); t=np.linspace(0,1,5)[:,None]; d=n*.50+dn*R.uniform(.15,.50)+lt*R.uniform(.7,1.2)+R.randn(3)*.12; d/=np.linalg.norm(d); out.append((p-n*.0006+n*.0012*t+d*L*t+(dn*.32-n*.12)*L*t**2,.000048*R.uniform(.7,1.3)))
    print('whiskers and brow hairs',len(out),'given up',bad); return out
_c={}
def posed(pose=None,skinfit=True):
    """pose -> dict(clay, skin, parts (V,F,mat), eyes, cornea, whiskers, M)"""
    if 'rig' not in _c: _c['rig']=Rig(); _c['eyes']=eyes(); _c['wh']=whiskers()
    R=_c['rig']; pose=pose or {}; M=fk(pose); B=R.rest(pose) if R.cor is not None else V0.copy(); O=np.zeros_like(V0); O[:NS]=FUR['off']; X=R.lbs(M,B)[0]; Y=R.lbs(M,B+O)[0]; T=lambda b,P:P@M[IX[b]][:3,:3].T+M[IX[b]][:3,3]
    out=dict(clay=X[:NS],skin=Y[:NS],M=M); keep=[n for n in NAMES[1:] if n[0][:3]!='eye']; vi=np.concatenate([np.arange(a,a+c) for _,a,c in keep]); lut=np.full(len(V0),-1); lut[vi]=np.arange(len(vi)); fi=np.flatnonzero((lut[F0]>=0).all(1)); out['parts']=(X[vi],lut[F0[fi]],MAT[fi]); (I,Fi,uv),(C,Fc,_)=_c['eyes']; m=np.array([1,-1,1.])
    out['eyes']=[(T('eyeL',I),Fi,uv),(T('eyeR',I*m),Fi[:,::-1],uv*[-1,1]+[1,0])]; out['cornea']=[(T('eyeL',C),Fc),(T('eyeR',C*m),Fc[:,::-1])]; out['whiskers']=[(T('head',p),r) for p,r in _c['wh']]; return out
def fitpose(k): return json.load(open(D+'fits2.json'))[k]
