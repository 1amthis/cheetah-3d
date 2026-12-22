"""Hair strands from the shared fur field. strands(...) -> points (N,K,3), radius (N), root and tip colour (linear), all numpy; used for Cycles and, thinned out, for the web."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from model import *; import cv2; from scipy.spatial import cKDTree; from scipy.ndimage import map_coordinates,gaussian_filter
TEX=paths.TEX; UVC=np.load(D+'uv2b.npz')['U']; lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); A0=.5*np.linalg.norm(np.cross(V0[FS[:,2]]-V0[FS[:,0]],V0[FS[:,3]]-V0[FS[:,1]]),axis=1)
_t={}
def tex(size=4096):
    if size not in _t: im=cv2.imread(TEX+f'coat_{size}.png',-1).astype(np.float32)/255; _t[size]=np.concatenate([lin(im[...,2::-1]),im[...,3:]],-1).astype(np.float32)
    return _t[size]
def sample(im,uv): h=im.shape[0]; return cv2.remap(im,(uv[:,0]*h-.5).astype(np.float32).reshape(-1,1),((1-uv[:,1])*h-.5).astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR)[:,0] if len(uv)<32000 else np.concatenate([sample(im,a) for a in np.array_split(uv,len(uv)//30000+1)])
def noise3(X,f,seed):
    g=gaussian_filter(np.random.RandomState(seed).randn(28,28,28,3).astype(np.float32),(.7,.7,.7,0),mode='wrap')*2.4; q=(X*f).T%28; return np.stack([map_coordinates(g[...,i],q,order=1,mode='grid-wrap') for i in range(3)],-1)
def roots(n,seed,w=None):
    R=np.random.RandomState(seed); p=A0*(1 if w is None else w); f=R.choice(len(FS),n,p=p/p.sum()); u=R.uniform(size=(n,2)); return f,u,R
def bil(A,f,u): a,b=u[:,:1],u[:,1:]; q=A[FS[f]]; w=np.stack([(1-a)*(1-b),a*(1-b),a*b,(1-a)*b],1)[...,0]; return (q*w[...,None]).sum(1) if A.ndim==2 else (q*w).sum(1)
def frames(P_,f,u):
    a,b=u[:,:1],u[:,1:]; q=P_[FS[f]]; return (q[:,1]-q[:,0])*(1-b)+(q[:,2]-q[:,3])*b,(q[:,3]-q[:,0])*(1-a)+(q[:,2]-q[:,1])*a
def lookw(X):
    """0 on the muzzle and round the eyes, where hairs hang over lips, leather and lids and must keep their root colour; 1 elsewhere"""
    q=Face.toh(X); s1=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); return np.where(q[:,0]<170,s1((q[:,0]-104)/30),1.)
_sc={}
def surfcol(im,n=3000000):
    """rest-surface points with their coat colour, to look up the colour under any place along a hair"""
    if 'T' not in _sc:
        f,u,_=roots(n,99,density()*np.clip(TAG[FS[:,0]]=='head',.6,1.)); P=bil(V0[:NS],f,u); uv=(UVC[f]*np.stack([(1-u[:,0])*(1-u[:,1]),u[:,0]*(1-u[:,1]),u[:,0]*u[:,1],(1-u[:,0])*u[:,1]],1)[...,None]).sum(1); _sc.update(T=cKDTree(P,balanced_tree=False,compact_nodes=False),c=sample(im,uv))
    return _sc['T'],_sc['c']
def curves(P_,n,d,L,H,t,droop,bend):
    """hair arc: leaves the skin steeply, then lies along the comb direction at the coat height"""
    x=t[None,:,None]; ln=np.sqrt(np.maximum(L**2-H**2,(.35*L)**2))[:,None,None]; up=1-(1-x)**1.22; return P_[:,None]+d[:,None]*ln*x**1.12+n[:,None]*(H[:,None,None]*up)+droop[:,None]*x**2+bend[:,None]*x**2
def rough(Xr):
    """0..1: how lifted and uneven the coat is"""
    q0=Face.toh(Xr); ay=np.abs(q0[:,2]); hdw=np.clip((290-q0[:,0])/40,0,1)*(q0[:,1]>-140); s1=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); rg=.22+hdw*np.maximum(.42*s1((q0[:,0]-92)/45)*s1((q0[:,1]-100)/25),.50*s1((q0[:,0]-150)/50)*s1((62-q0[:,1])/30))-hdw*.12*s1((110-q0[:,0])/30)
    pxn=577-Xr[:,0]/K; pyn=565-Xr[:,2]/K
    rg=np.maximum(rg,(1-hdw)*np.maximum(.60*s1((470-pxn)/60)*s1((225-pyn-.12*np.abs(577-pxn-60))/28)*s1((.045-np.abs(Xr[:,1]))/.03),.13)*s1((400-pyn)/60)); return rg
def density():
    """relative number of hairs per area, per face: more where they are short, most on the face"""
    ts=TAG[FS[:,0]]; q_=Face.toh(V0[FS].mean(1)); return np.clip((FUR['len'][FS].mean(1)/9.)**-.55,.5,1.6)*np.where(np.isin(ts,['head','lip','nose'])&(q_[:,0]<170),2.2,1.)*np.where(ts=='earin',.8,1.)
def strands(po,n,seed=0,K_=6,select=None,texsize=4096,rad=.055,clump=.55,lenmul=1.,dens=None,over=1.):
    """po = posed() dict; select(P,N)->bool culls roots; rad in mm"""
    im=tex(texsize); w=np.ones(len(FS)) if dens is None else dens; f,u,R=roots(int(n*over),seed,w); uv=(UVC[f]*np.stack([(1-u[:,0])*(1-u[:,1]),u[:,0]*(1-u[:,1]),u[:,0]*u[:,1],(1-u[:,0])*u[:,1]],1)[...,None]).sum(1)
    Y=po['skin']; Nv=vnormals(po['clay'],FS); P_=bil(Y,f,u); N_=bil(Nv,f,u); N_/=np.linalg.norm(N_,axis=1,keepdims=True); L=bil(FUR['len'],f,u)*1e-3; H=bil(FUR['thick'],f,u)*1e-3; ok=(L>.0012)
    if select is not None: ok&=select(P_,N_)
    c=sample(im,uv); ok&=c[:,3]>R.uniform(.25,.75,len(c)); k=np.flatnonzero(ok); f,u,P_,N_,L,H,c=f[k],u[k],P_[k],N_[k],L[k]*lenmul,H[k],c[k]; n=len(k)
    # comb direction carried from the rest pose by the quad it grows on
    V_=V0[:NS]; e1,e2=frames(V_,f,u); g1,g2=frames(Y,f,u); dr=bil(FUR['dir'],f,u); a11=(e1*e1).sum(1);a12=(e1*e2).sum(1);a22=(e2*e2).sum(1);b1=(dr*e1).sum(1);b2=(dr*e2).sum(1);dt=a11*a22-a12**2+1e-20; d=g1*((b1*a22-b2*a12)/dt)[:,None]+g2*((a11*b2-a12*b1)/dt)[:,None]; d-=(d*N_).sum(1,keepdims=True)*N_; d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
    Xr=bil(V_,f,u); nz=noise3(Xr,28,1)*.13+noise3(Xr,95,2)*.17+noise3(Xr,210,3)*.13; d=d+nz*.8+R.randn(n,3)*.085; d-=(d*N_).sum(1,keepdims=True)*N_; d/=np.linalg.norm(d,axis=1,keepdims=True)
    # where the coat is lifted and uneven: crown, nape, shoulders, cheek ruff, chest; smooth on the muzzle and legs
    rg=rough(Xr); n1,n2=noise3(Xr,48,11),noise3(Xr,105,12); lift=np.clip(1+rg*(.42*n1[:,0]+.26*n2[:,0]),.45,1.9); d=d+(n1*.26+n2*.20)*rg[:,None]; d-=(d*N_).sum(1,keepdims=True)*N_; d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9
    # three kinds of hair: undercoat, coat, guard; plus strays
    q=R.uniform(size=n); lf=np.where(q<.30,R.uniform(.60,.85,n),np.where(q<.97,R.uniform(.93,1.04,n),R.uniform(1.06,1.2,n))); st=R.uniform(size=n)<.022+.05*rg; hv=np.where(q<.30,R.uniform(.35,.70,n),R.uniform(.92,1.03,n))*lift; L=L*lf; H=np.minimum(H*hv*np.where(st,R.uniform(1.2,1.9,n),1),L*.92); d=np.where(st[:,None],d+R.randn(n,3)*.30,d); d-=(d*N_).sum(1,keepdims=True)*N_; d/=np.linalg.norm(d,axis=1,keepdims=True)
    dk=np.clip((.13-c[:,:3].mean(1))/.08,0,1); L=L*(1+.05*dk); H=np.minimum(H*(1+.22*dk),L*.95)          # spot hairs lie on top (n66)
    # The pattern of a real coat sits on its surface: each visible stretch of hair has the colour of the spot map right under it (n66, n618). So the
    # colour is looked up part way along the hair and near its tip, with some scatter, not only at its root.
    a11,a12,a22=(g1*g1).sum(1),(g1*g2).sum(1),(g2*g2).sum(1); b1,b2=(d*g1).sum(1),(d*g2).sum(1); dt=a11*a22-a12**2+1e-20; dR=e1*((b1*a22-b2*a12)/dt)[:,None]+e2*((a11*b2-a12*b1)/dt)[:,None]; dR/=np.linalg.norm(dR,axis=1,keepdims=True)+1e-9
    T_,sc=surfcol(im); jt=R.randn(n)*.045; lw=lookw(Xr); look=lambda x:(lambda q:np.where(q[:,3:]>.5,q,c))(sc[T_.query(Xr+dR*(L*(x+jt)*lw)[:,None],workers=4)[1]]); cm,ct=look(.45)[:,:3],look(.93)[:,:3]
    droop=np.zeros((n,3)); droop[:,2]=-.18*L*np.clip((L-.016)/.02,0,1); side=np.cross(N_,d); bend=side*(R.randn(n)*.075*L)[:,None]+N_*(R.randn(n)*.025*L)[:,None]; t=np.linspace(0,1,K_); C=curves(P_,N_,d,L,H,t,droop,bend)
    # clumps: tips lean towards a leader hair, at two sizes
    for sz,amt in((.26,clump),(.62,clump*.38)):
        cs=np.clip(np.median(L)*sz,.0011,.0075); m=int(min(n*.25,max(20,A_sel(P_)/(cs*cs)))) ; g=R.choice(n,m,replace=False); T=cKDTree(P_[g]); dd,i=T.query(P_,workers=4); ld=g[i]; am=amt*np.clip(1.25-dd/(1.6*cs),0,1)*np.clip(.55+.5*noise3(Xr,70,5)[:,1],.1,1.1)*np.where(st,.15,1); same=np.abs(c[:,:3].mean(1)-c[ld,:3].mean(1))<.12; am=np.where(same,am,am*.35)*(.75+.5*rg); C=C+(C[ld]-C)*(am[:,None]*t[None]**1.4)[...,None]
    # colour: a dark-rooted hair is dark to the tip; pale hairs have a paler root and some carry dark tips (ticking)
    vr=np.exp(R.randn(n)*.17)[:,None]*(1+R.randn(n,3)*.025); root=cm*vr; lum=root.mean(1); dark=np.clip((.13-lum)/.08,0,1)[:,None]; r0=root*(1-dark)*1.0+root*dark; tick=(R.uniform(size=n)<.12+.16*rg)*np.clip((lum-.13)/.1,0,1); wh=np.clip((lum-.30)/.35,0,1)[:,None]; tip=ct*vr*(1+.04*(1-dark)); tip=tip*(1-(tick*.62)[:,None]); rootc=r0*((np.array([.62,.55,.50])*(1-wh)+np.array([.95,.93,.90])*wh)*(1-dark)+dark); d0=np.clip((.13-c[:,:3].mean(1))/.08,0,1)[:,None]; base=c[:,:3]*vr*((np.array([.50,.44,.40])*(1-wh)+np.array([.85,.83,.80])*wh)*(1-d0)+d0)
    return C.astype(np.float32),(np.where(q<.30,.8,1.)*rad*1e-3*np.clip(L/.008,.7,1.3)).astype(np.float32),np.clip(rootc,0,1).astype(np.float32),np.clip(tip,0,1).astype(np.float32),dict(f=f,u=u,L=L,N=N_,d=d,dark=dark[:,0],base=np.clip(base,0,1).astype(np.float32))
def A_sel(P_): 
    """rough area covered by the points: occupied 6 mm cells"""
    return len(np.unique(np.floor(P_/.006).astype(int),axis=0))*.006**2*.75
