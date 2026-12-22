"""Skeleton, skin weights, corrective shapes for data/mesh2a.npz.  numpy version (same maths as the exported armature).
Pose dict: bone -> sagittal degrees (+ swings the far end of a downward bone forward), 'yaw_'+bone, 'roll_'+bone degrees, 'tx_'/'tz_'+bone metres (shoulder-blade slide), 'dx','dz' root; 'jaw' positive opens the mouth, 'blinkL'/'blinkR' 0..1."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np, scipy.sparse as sp, os
from shape import *
from build import lap
D=paths.DATA
Z=np.load(D+'mesh2a.npz'); V0=Z['V']; F=Z['F']; NS_=int(Z['nskin']); TAG=Z['tag']; AUX=Z['aux']; MIR=Z['mir']; PARTS=[(a.split('|')[0],int(a.split('|')[1]),int(a.split('|')[2])) for a in Z['names']]
# ---------------- skeleton: name -> (parent, pivot (x,y,z) m)
def pp(px,py,y=0.): q=P(px,py); return np.array([q[0],y,q[1]])
B={'pelvis':(None,pp(715,216)),'l1':('pelvis',pp(700,214)),'l2':('l1',pp(662,215)),'l3':('l2',pp(624,221)),'l4':('l3',pp(586,228)),'t1':('l4',pp(548,233)),'thorax':('t1',pp(505,236)),
 'neck1':('thorax',pp(408,240)),'neck2':('neck1',pp(384,214)),'neck3':('neck2',pp(362,187)),'head':('neck3',pp(340,166)),'jaw':('head',hp(212,14,0))}
TP=[(797,240),(807,276),(812,310),(817,344),(829,378),(849,405),(873,422),(899,431),(925,435),(951,436)]
for i,q in enumerate(TP): B[f'tail{i}']=(f'tail{i-1}' if i else 'pelvis',pp(*q))
JN={'scap':('thorax',(430,226),.046),'arm':('scap',(378,277),.074),'fore':('arm',(441,362),.067),'carp':('fore',(432,498),.052),'fpaw':('carp',(424,548),.049),
    'fem':('pelvis',(756,246),.052),'tib':('fem',(690,364),.067),'meta':('tib',(737,474),.053),'hpaw':('meta',(692,546),.049)}
for s,q in (('L',1),('R',-1)):
    for b,(par,px,y) in JN.items(): B[b+s]=(par if par in('thorax','pelvis') else par+s,pp(*px,y*q))
    for fi,(nm,par) in enumerate((('ftoe','fpaw'),('htoe','hpaw'))):
        for t in range(4): r=Z['toes'][fi,t]; B[f'{nm}{t}{s}']=(par+s,np.array([r[0]+.004,r[1]*q,.020]))
    B['ear'+s]=('head',Z['earc']*[1,q,1]); B['eye'+s]=('head',Z['eyec']*[1,q,1]); B['lidU'+s]=('head',Z['eyec']*[1,q,1]); B['lidD'+s]=('head',Z['eyec']*[1,q,1])
ORDER=list(B); IX={b:i for i,b in enumerate(ORDER)}
LAX,LANG=Z['lidax'],Z['lidang']
def rotm(t,y,r):
    t,y,r=np.radians([t,y,r]); Ry=np.array([[np.cos(t),0,-np.sin(t)],[0,1,0],[np.sin(t),0,np.cos(t)]]); Rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]]); Rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]]); return Rz@Ry@Rx
def axrot(a,deg): t=np.radians(deg); K_=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K_+(1-np.cos(t))*K_@K_
# control groups: one digitised angle drives several bones
GROUP={'lumbar':(('l1',.5),('l2',.5)),'mid':(('l3',.5),('l4',.5)),'chest':(('t1',.5),('thorax',.5)),'neckb':(('neck2',.5),('neck3',.5))}
for i in range(5): GROUP[f'tl{i}']=((f'tail{2*i}',.5),(f'tail{2*i+1}',.5))
for s in 'LR':
    GROUP['ftoes'+s]=tuple((f'ftoe{t}{s}',(.86,1.,1.05,.80)[t]) for t in range(4)); GROUP['htoes'+s]=tuple((f'htoe{t}{s}',(.84,1.04,1.,.82)[t]) for t in range(4))
def expand(pose):
    """groups -> bones; the blade also slides when it swings (dorsal edge moves back and up as the limb goes forward)"""
    p={}
    for k,v in pose.items():
        pre=''; b=k
        for q in('yaw_','roll_','tx_','tz_'):
            if k.startswith(q): pre,b=q,k[len(q):]
        if b in GROUP:
            for c,w in GROUP[b]: p[pre+c]=p.get(pre+c,0)+v*w
        else: p[k]=p.get(k,0)+v
    for s in 'LR':
        a=p.get('scap'+s,0); p['tx_scap'+s]=p.get('tx_scap'+s,0)+.00055*a; p['tz_scap'+s]=p.get('tz_scap'+s,0)-.00004*abs(a)
    return p
def fk(pose):
    p=expand(pose); M=np.zeros((len(ORDER),4,4))
    for b in ORDER:
        par,c=B[b]; R=rotm(p.get(b,0)*(-1 if b=='jaw' else 1),p.get('yaw_'+b,0),p.get('roll_'+b,0))
        if b[:3]=='lid': q=p.get('blink'+b[-1],0); R=axrot(LAX if b[-1]=='L' else LAX*[-1,1,-1],LANG[0]*q if b[3]=='U' else -LANG[1]*q)   # mirrored axis (pseudo-vector), same angle
        if b[:3]=='ear' and p.get('twist'+b[-1],0): R=R@axrot(np.array([-.10,.75,.66])/1.0040 if b[-1]=='L' else np.array([.10,.75,-.66])/1.0040,p['twist'+b[-1]])          # about the ear's own long axis: + turns the opening outward and back
        if 'Q_'+b in p: R=p['Q_'+b]                                    # simulated bones (tail) give their local rotation directly
        L=np.eye(4); L[:3,:3]=R; L[:3,3]=c-R@c+np.array([p.get('tx_'+b,0),0,p.get('tz_'+b,0)])
        if par is None: L[0,3]+=p.get('dx',0); L[1,3]+=p.get('dy',0); L[2,3]+=p.get('dz',0); M[IX[b]]=L
        else: M[IX[b]]=M[IX[par]]@L
    return M
# ---------------- weights
ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def segd(Q,a,b): a,b=np.array(a,float),np.array(b,float); d=b-a; t=np.clip((Q-a)@d/(d@d),0,1); return np.linalg.norm(Q-a-t[:,None]*d,axis=1)
def weights(smooth=14):
    X=V0[:NS_]; n=len(X); px=np.stack([577-X[:,0]/K,565-X[:,2]/K],1); y=np.abs(X[:,1]); side=np.where(Z['side']>.25,1,np.where(Z['side']<-.25,-1,0)); W=np.zeros((n,len(ORDER)))
    # axial coordinate
    S=Surf(); uu=np.linspace(0,NS-1,600); tt=np.linspace(-.15,1.15,60); T,Bm=S.T(uu),S.B(uu); G=T[:,None]+(Bm-T)[:,None]*tt[None,:,None]; G=np.stack([577-G[...,0]/K,565-G[...,1]/K],-1).reshape(-1,2); d,i=cKDTree(G).query(px,k=6); u=(uu[i//60]/(d+.3)).sum(1)/(1/(d+.3)).sum(1)
    chain=['pelvis','l1','l2','l3','l4','t1','thorax','neck1','neck2','neck3','head']; bk=[34.8,32.9,31.0,29.1,27.2,25.1,20.2,18.4,16.7,15.0]; hw=[1.3,1.3,1.3,1.3,1.3,1.5,1.5,1.1,1.1,1.1]
    C=np.stack([np.ones(n)]+[ss((b+h-u)/(2*h)) for b,h in zip(bk,hw)]+[np.zeros(n)],1); ax=C[:,:-1]-C[:,1:]
    tail=np.isin(TAG,['tail']); 
    for k,b in enumerate(chain): W[:,IX[b]]=ax[:,k]
    W[tail]=0; W[tail,IX['pelvis']]=1
    # tail by arc length
    from cage import build as _b
    tl=np.array(TP,float); 
    ut=Z['uv'][:,0]; tk=[(577-B[f'tail{i}'][1][0]/K,565-B[f'tail{i}'][1][2]/K) for i in range(10)]
    seg=np.array(TP+[(978,436)],float); c=np.r_[0,np.cumsum(np.linalg.norm(np.diff(seg,axis=0),axis=1))]; best=np.full(n,1e9); s_=np.zeros(n)
    for k in range(len(seg)-1): dd=seg[k+1]-seg[k]; t=(px-seg[k])@dd/(dd@dd); t=np.clip(t,-.8 if k==0 else 0,1); e=np.linalg.norm(px-seg[k]-t[:,None]*dd,axis=1); m=e<best; best[m]=e[m]; s_[m]=(c[k]+t*np.linalg.norm(dd))[m]
    tm=tail|(np.isin(TAG,['rump','body'])&(px[:,0]>764)&(best<34)); fc=np.where(tail,1,1-ss((best-15)/18)); h=np.r_[25,17,np.full(8,12.)]; CT=np.stack([np.ones(n)]+[ss((s_-c[k]+h[k])/(2*h[k])) for k in range(10)]+[np.zeros(n)],1); CT[:,1:]*=fc[:,None]; q=CT[:,:-1]-CT[:,1:]
    keep=W[tm].copy()*q[tm,:1]; W[tm]=keep
    for k in range(10): W[tm,IX[f'tail{k}']]+=q[tm,k+1]
    lat=ss((y-.012)/.038)
    for s,sg in(('L',1),('R',-1)):
        on=side==sg
        def plane(j,a,b,h):
            j,a,b=[np.array(q,float) for q in(j,a,b)]; n_=(j-a)/np.linalg.norm(j-a)+(b-j)/np.linalg.norm(b-j); n_/=np.linalg.norm(n_); return ss(((px-j)@n_)/(2*h)+.5)
        # ---- fore limb
        SC,SH,EL,CA,MC,TO=(446,208),(378,277),(441,362),(432,498),(424,548),(400,556)
        dm=np.minimum(segd(px,(440,214),(392,282))-30,segd(px,(392,284),(444,356))-27); low=ss((px[:,1]-352)/34); inl=np.isin(TAG,['fore','foretoe','dew']); m=(1-ss(dm/np.where(px[:,1]<330,68,50)))*lat; m=np.where(inl,np.maximum(m,low),m*(1-ss((px[:,1]-372)/20)*(~inl))); m=np.where(on,m,0)
        top=ss((px[:,1]-198)/26); m=m*np.where(inl,1,np.maximum(top,.0))
        b1=plane(SH,SC,EL,30)*1.; b1=np.maximum(b1,ss((px[:,1]-300)/60)); b2=plane(EL,SH,CA,15); b3=plane(CA,EL,MC,10); b4=plane(MC,CA,TO,10)
        L=[1-b1,b1*(1-b2),b1*b2*(1-b3),b1*b2*b3*(1-b4),b1*b2*b3*b4]; W*=(1-m)[:,None]
        for b,w in zip(('scap','arm','fore','carp','fpaw'),L): W[:,IX[b+s]]+=m*w
        # ---- hind limb
        HI,ST,HK,MT,TO=(756,246),(690,364),(737,474),(692,546),(650,556)
        dm=np.minimum(segd(px,(752,250),(700,352))-38,segd(px,(778,262),(738,345))-18); inl=np.isin(TAG,['hind','hindtoe']); pl=ss(((px-np.array(HI,float))@np.array([-.42,.907]))/88+.42); m=(1-ss(dm/44))*lat*pl; lo2=ss((px[:,1]-318)/46); m=np.where(inl,np.maximum(m,lo2),m); m=np.where(on,m,0)
        k2=plane(ST,HI,HK,19); k3=plane(HK,ST,MT,12); k4=plane(MT,HK,TO,11); L=[1-k2,k2*(1-k3),k2*k3*(1-k4),k2*k3*k4]; W*=(1-m)[:,None]
        for b,w in zip(('fem','tib','meta','hpaw'),L): W[:,IX[b+s]]+=m*w
        for fi,(nm,par) in enumerate((('ftoe','fpaw'),('htoe','hpaw'))):
            on2=on&(TAG==('foretoe' if fi==0 else 'hindtoe'))|(on&(AUX[:,4:8].sum(1)>0)&np.isin(TAG,['fore','hind'])&(TAG==('fore' if fi==0 else 'hind')))
            for t in range(4): w=AUX[:,4+t]*on2; mv=W[:,IX[par+s]]*w; W[:,IX[f'{nm}{t}{s}']]+=mv; W[:,IX[par+s]]-=mv
    # smooth on the mesh; face features are added afterwards
    La=lap(F[(F<NS_).all(1)],NS_); keepT=np.isin(TAG,['foretoe','hindtoe'])
    for _ in range(smooth): W2=.4*W+.6*(La@W); W=np.where(keepT[:,None],W,W2)
    # the armpit / elbow flap and the tail head get a wider blend
    r1=segd(px,(436,262),(446,356)); r2=segd(px,(786,232),(806,270)); ex=np.maximum(1-ss((r1-30)/40),1-ss((r2-16)/26))*np.isin(TAG,['body','fore','rump','tail','hind'])
    for _ in range(24): W=W+(.6*ex)[:,None]*(La@W-W)
    # ---- head parts
    hd=IX['head']; head=np.isin(TAG,['head','nose','lip','mouth','lid','lidin','ear','earin']); Q=Face.toh(X); 
    # the ears sit on the skull: the skin at their root follows the head, not the neck
    fe=(1-ss((cKDTree(X[np.isin(TAG,['ear','earin'])]).query(X)[0]-.006)/.036))*np.isin(TAG,['ear','earin','head','body']); nk=[IX[b] for b in('neck1','neck2','neck3','thorax')]; W[:,hd]+=fe*W[:,nk].sum(1); W[:,nk]*=(1-fe)[:,None]
    fix=np.full(n,np.nan); j=AUX[:,1]; full=AUX[:,3]>.999; fix[full]=j[full]; s_,h_=Q[:,0],Q[:,1]; ext=np.isin(TAG,['head','nose','body','lid','ear','earin']); mline=-44+0*s_
    fix[ext&(h_>mline+16)]=0; fix[(s_>300)|(~head&(TAG!='body'))]=0; fix[ext&(h_<mline-14)&(s_<172)&(TAG!='body')]=1; fix[(u>17.6)]=0
    jw=np.where(np.isnan(fix),.4,fix); fr=np.isnan(fix)
    for _ in range(500): jw[fr]=(La[fr]@jw)
    mv=W[:,hd]*jw; rest=W[:,IX['neck3']]*jw*.6; W[:,IX['jaw']]=mv+rest; W[:,hd]-=mv; W[:,IX['neck3']]-=rest
    # the turn of an ear is shared by 3 cm of skin round its root (it used to sit in one ring of faces, which folded)
    er=np.isin(TAG,['ear','earin']); ho=np.flatnonzero(np.isin(TAG,['head','body'])); de=np.where(er,0,cKDTree(X[er]).query(X)[0]); di=np.where(er,cKDTree(X[ho]).query(X)[0],0); ew=np.where(er,np.minimum(1,.45+di/.016*.55),np.clip(.45*(1-de/.034),0,1)); fr_=(er&(di<.016))|(~er&(de<.034)&np.isin(TAG,['head','body']))
    for _ in range(260): ew[fr_]=(La[fr_]@ew)
    ew[~er&~np.isin(TAG,['head','body'])]=0
    for s,sg in(('L',1),('R',-1)):
        e=ew*(side==sg); mv=W[:,hd]*e; W[:,IX['ear'+s]]=mv; W[:,hd]-=mv
        for b,sn in(('lidU',1),('lidD',-1)): e=np.clip(AUX[:,0]*sn,0,1)*(side==sg); mv=W[:,hd]*e; W[:,IX[b+s]]=mv; W[:,hd]-=mv
    # prune to four influences
    o=np.argsort(-W,1)[:,:4]; w=np.take_along_axis(W,o,1); w[w<.004]=0; w/=w.sum(1,keepdims=True); W4=np.zeros_like(W); np.put_along_axis(W4,o,w,1); W4=.5*(W4+W4[MIR][:,[IX[b[:-1]+{'L':'R','R':'L'}[b[-1]]] if b[-1] in 'LR' and b[:-1]+{'L':'R','R':'L'}[b[-1]] in IX else IX[b] for b in ORDER]])
    o=np.argsort(-W4,1)[:,:4]; w=np.take_along_axis(W4,o,1); w/=w.sum(1,keepdims=True); W=np.zeros_like(W4); np.put_along_axis(W,o,w,1)
    # rigid parts
    A=np.zeros((len(V0),len(ORDER))); A[:NS_]=W
    for nm,a,c in PARTS[1:]:
        if nm[:3]=='eye': b='eye'+nm[-1]
        elif nm[:5]=='clawd': b='carp'+nm[-1]
        elif nm[:4]=='claw': b=('ftoe' if nm[4]=='f' else 'htoe')+nm[5]+nm[-1]
        elif nm[0]=='J': b='jaw'
        else: b='head'
        A[a:a+c,IX[b]]=1
    return A
class Rig:
    def __init__(s,fresh=False):
        p=D+'weights2a.npz'; import hashlib; h=hashlib.md5(open(D+'../scripts/m2/fold.py','rb').read()+open(__file__,'rb').read().split(b'# ---------------- weights',1)[1]+repr(B).encode()+V0.tobytes()).hexdigest()      # only what the weights and shapes depend on
        if not fresh and os.path.exists(p) and str(np.load(p)['h'])==h: s.W=np.load(p)['W'].astype(np.float32)
        else: s.W=weights().astype(np.float32); np.savez_compressed(p,W=s.W,h=h)
        s.Ws=sp.csr_matrix(s.W); s.Vh=np.c_[V0,np.ones(len(V0))]; sk=F[(F<NS_).all(1)]; s.La=lap(sk,NS_); s.cor=None; s.sk=sk
        c=D+'correct2a.npz'
        if os.path.exists(c):
            z=np.load(c,allow_pickle=True)
            if str(z['h'])==h: s.cor=(z['keys'].tolist(),z['D'])
        s.h=h
    def lbs(s,M,V=None):
        T=(s.Ws@M.reshape(len(ORDER),16)).reshape(-1,4,4); X=s.Vh if V is None else np.c_[V,np.ones(len(V))]; return np.einsum('nij,nj->ni',T[:,:3],X),T
    def mush_setup(s,it=10,lam=.5):
        """delta mush: rest detail relative to a smoothed rest surface"""
        s.it=it; s.sm=lambda X:_smooth(s.La,X,it); X=V0[:NS_]; R=s.sm(X); s.fr=_frames(R,s.sk); s.det=np.einsum('nji,nj->ni',s.fr,X-R)
    def dm(s,M):
        X,T=s.lbs(M); Y=X[:NS_]; R=s.sm(Y); f=_frames(R,s.sk); Q=R+np.einsum('nij,nj->ni',f,s.det); w=s.mask; X=X.copy(); X[:NS_]=Y*(1-w)+Q*w; return X
    @property
    def mask(s):
        if not hasattr(s,'_m'): m=np.isin(TAG,['body','fore','hind','rump','tail']).astype(float); m*=np.clip((V0[:NS_,2]-.06)/.05,0,1); 
        else: return s._m
        for _ in range(10): m=np.minimum(m,.5*m+.5*(s.La@m))
        s._m=m[:,None]; return s._m
    def rest(s,pose):
        """rest shape with the pose-driven correctives added"""
        V=V0.copy(); ks,Dl=s.cor; p=expand(pose)
        for i,k in enumerate(ks):
            a=activation(k,p)
            if a>1e-4: V[:NS_]+=a*Dl[i]
        return V
    def pose(s,pose,corr=True):
        M=fk(pose); V=None
        if corr and s.cor is not None:
            V=s.rest(pose)
        return s.lbs(M,V)[0],M
def _smooth(La,X,it):
    for _ in range(it): X=.5*X+.5*(La@X)
    return X
def _frames(X,sk):
    n=np.cross(X[sk[:,2]]-X[sk[:,0]],X[sk[:,3]]-X[sk[:,1]]); N=np.zeros_like(X); np.add.at(N,sk.ravel(),np.repeat(n,4,0)); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if not hasattr(_frames,'nb') or len(_frames.nb)!=len(X):
        nb=np.zeros(len(X),int); nb[sk.ravel()]=np.roll(sk,-1,1).ravel(); _frames.nb=nb
    t=X[_frames.nb]-X; t-=(t*N).sum(1,keepdims=True)*N; t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-12; return np.stack([t,np.cross(N,t),N],-1)
# ---------------- pose-driven corrective shapes: key 'bone:angle' (several bones of a group move together)
CKEYS=[f'{b}{s}:{a}' for s in 'LR' for b,a in (('scap',35),('scap',-30),('arm',55),('arm',-60),('fore',60),('fore',115),('carp',-60),('carp',-115),('carp',45),('fem',60),('fem',-50),('tib',-55),('tib',-110),('tib',45),('meta',50),('meta',105),('meta',-45),('hpaw',50))]+['flex:1','ext:1','neck1:40','neck1:-40','neckb:45','neckb:-45','head:35','head:-35','tl0:50','tl0:-60','tl0:-110','tl1:-60','tl1:60','jaw:28','yaw_neckb:32','yaw_neckb:-32','belly:1','twistL:90','twistR:90','tz_scapL:0.04','tz_scapR:0.04','pinL:1','pinR:1','throat:1','breath:1','nostr:1']
import fold as _fold
COMBO={**{f'fold{"ABC"[i]}{s}:1':{b+s:v for b,v in q.items()} for i,(_,q) in enumerate(_fold.FOLD) for s in 'LR'},**{f'crB{s}:1':{f'arm{s}':52.,f'fore{s}':112.} for s in 'LR'},**{f'crC{s}:1':{f'fem{s}':46.,f'tib{s}':-103.} for s in 'LR'}}      # two joints folded at once: crouch, gathered gallop, sit; added on top of the single-joint shapes
KEYA={}                                             # bone -> sorted key angles; neighbours share the range (piecewise linear), the last one may overshoot by 10 %
NSINGLE=len(CKEYS); CKEYS=CKEYS+list(COMBO)
for k in CKEYS: KEYA.setdefault(k.split(':')[0],[]).append(float(k.split(':')[1]))
def belly():
    """loose abdominal skin: hangs in front of the thigh when the animal walks, stands easy or sits (o61, n569, o206); 0 = tucked as in n618"""
    X=V0[:NS_]; px=577-X[:,0]/K; S=Surf(); uu=np.linspace(18,NS-1,300); T,B_=S.T(uu),S.B(uu); xb=577-B_[:,0]/K; zb=np.interp(px,xb,B_[:,1]); zt=np.interp(px,xb,T[:,1]); t=np.clip((X[:,2]-zb)/(zt-zb),0,1); a=np.where(px<668,np.exp(-((px-668)/66)**2),np.exp(-((px-668)/42)**2)); w=a*(1-ss(t/.55))*(1-ss((np.abs(X[:,1])-.045)/.05))*np.isin(TAG,['body'])
    La=lap(F[(F<NS_).all(1)],NS_)
    for _ in range(12): w=.5*w+.5*(La@w)
    d=np.zeros((NS_,3)); d[:,2]=-.052*w; d[:,1]=-.10*X[:,1]*w; return d
def earstalk(s):
    """ear turned back: the wide open base folds into a narrow stalk, so a rounded dome stands on the skull (o207, n501)"""
    X=V0[:NS_]; q=1 if s=='L' else -1; c=Z['earc']*[1,q,1]; ax=np.array([-.10,.75*q,.66]); ax/=np.linalg.norm(ax); d_=X-c; a=d_@ax; on=np.isin(TAG,['ear','earin'])&(X[:,1]*q>0); top=a[on].max(); u=a/top; rad=d_-a[:,None]*ax; k=.26*(1-ss((u-.38)/.50))*on; D_=-rad*k[:,None]; return D_
SHUT=float(os.environ.get('SHUT',.6)); PHI=float(os.environ.get('PHI',130)); FLAT=float(os.environ.get('FLAT',.6))
def earpin(s):
    """ear laid flat back along the neck: the ear bends at its root, so the skin of the head stays where it is (gallop clip 697)"""
    X=V0[:NS_]; q=1 if s=='L' else -1; c=Z['earc']*[1,q,1]; ax=np.array([-.10,.75*q,.66]); ax/=np.linalg.norm(ax); on=np.isin(TAG,['ear','earin'])&(X[:,1]*q>0); d_=X-c; a=d_@ax; a0=np.percentile(a[on],12); a1=a[on].max(); u=np.clip((a-a0)/(a1-a0),0,None); rad=d_-a[:,None]*ax; L=a1-a0
    bk=np.array([-.93,.12*q,float(os.environ.get('BKZ',-.45))]); bk/=np.linalg.norm(bk); hx=np.cross(ax,bk); hx/=np.linalg.norm(hx); TH=np.degrees(np.arccos(ax@bk)); g=np.linspace(0,1.05,85); th=TH*ss(g/.55); dirs=np.stack([axrot(hx,t)@ax for t in th]); cl=np.vstack([np.zeros(3),np.cumsum((dirs[1:]+dirs[:-1])/2*(g[1]-g[0])*L,0)]); P=np.stack([np.interp(u,g,cl[:,i]) for i in range(3)],1)+c+a0*ax; Y=X.copy(); nf=np.array([.30,.35*q,.90]); nf/=np.linalg.norm(nf)      # the shell is pressed flat, its black back turned up
    for i in np.flatnonzero(on&(u>0)): R=axrot(hx,TH*float(ss(u[i]/.55)))@axrot(ax,PHI*q*float(ss(u[i]/.6))); r=R@rad[i]; f_=float(ss(u[i]/.45)); v_=r@nf; r=r-nf*v_*FLAT*f_; r[1]*=1-.12*f_; Y[i]=P[i]+r
    hv=np.array([.25,0,1.]); hv-=ax*(hv@ax); hv/=np.linalg.norm(hv); rh=(X-c)@hv; sh=SHUT*(1-ss(u/.75))*on; Y-=(hv*((rh-.016)*sh)[:,None])      # the lower rim of the cup is drawn up under the shell, so the opening closes
    La=lap(F[(F<NS_).all(1)],NS_); D_=Y-X
    hd=np.isin(TAG,['head','body']); de=cKDTree(X[on]).query(X)[0]; fr=(hd&(de<.034))|(on&(u<.03))
    for _ in range(160): D_[fr]=(La[fr]@D_)
    for _ in range(3): D_=.5*D_+.5*(La@D_)
    return D_
def throat():
    """neck stretched forward at speed: the throat is drawn up behind the jaw, so the head stands clear of the neck (clip 697)"""
    X=V0[:NS_]; a,b=B['neck2'][1],B['head'][1]; ax=(b-a)/np.linalg.norm(b-a); dn=np.array([ax[2],0,-ax[0]]); d=X-b; t,e=d@ax,d@dn; k=np.interp(t,[-.27,-.22,-.17,-.12,-.07,-.03,.01,.045,.07],[0,.12,.28,.44,.52,.46,.28,.07,0])*np.isin(TAG,['body','head','fore']); La=lap(F[(F<NS_).all(1)],NS_); from shape import Face; q=Face.toh(X); k=k*ss((q[:,0]-135-.5*np.clip(q[:,1]+60,0,80))/60)          # the jaw itself stays
    for _ in range(10): k=.5*k+.5*(La@k)
    D_=dn*(-e*k*ss(e/.055))[:,None]; D_[:,1]-=.16*X[:,1]*k*ss(e/.055); D_[np.linalg.norm(D_,axis=1)<2e-4]=0; return D_
def breath():
    """one breath in: the last ribs move out most, then the soft flank behind them; the ribs lift, the belly line sinks and the skin of the flank shifts back a little (sizes judged by eye)"""
    X=V0[:NS_]; x,z,y=X[:,0],X[:,2],X[:,1]; top=np.interp(x,[-.35,0,.25],[.78,.75,.77]); bot=np.interp(x,[-.35,-.15,0,.25],[.55,.51,.46,.42]); u=np.clip((z-bot)/(top-bot),0,1); a=np.interp(x,[-.31,-.24,-.14,-.03,.08,.18,.27],[0,.55,.85,1,.75,.35,0]); g=np.interp(u,[0,.2,.5,.8,.95],[.45,.8,1,.45,0]); m=np.isin(TAG,['body','rump']); La=lap(F[(F<NS_).all(1)],NS_); w=a*g*m
    for _ in range(14): w=.5*w+.5*(La@w)
    d=np.zeros((NS_,3)); d[:,1]=.0100*w*np.tanh(y/.035); lo=ss(1-u/.5); lo=.5*lo+.5*(La@lo); s=np.interp(x,[-.27,-.17,-.05,.10,.20],[0,.9,1,.5,0])*m
    for _ in range(14): s=.5*s+.5*(La@s)
    d[:,2]=-.0125*s*lo+.0035*w*ss((u-.45)/.3); d[:,0]=-.0045*w*ss(u/.4); return d
def nostr():
    """nostril wing drawn outward and the slit opened, on the breath in"""
    from shape import Face
    X=V0[:NS_]; Q=Face.toh(X); o=np.zeros_like(Q); La=lap(F[(F<NS_).all(1)],NS_)
    for q in(1,-1):
        r2=((Q[:,0]-24)/15)**2+((Q[:,1]+8)/12)**2+((Q[:,2]-27*q)/11)**2; w=np.exp(-r2*1.6)*(Q[:,1]>-60)*np.isin(TAG,['nose','head']); o[:,2]+=3.0*q*w; o[:,1]+=1.9*w*np.tanh((Q[:,1]+8)/3)
    d=Face.tom(Q+o)-X
    for _ in range(1): d=.5*d+.5*(La@d)
    return d
def jawdepth(r):
    """the lower lip stands hidden behind the upper one while the mouth is shut; when it opens the lower jaw shows its full depth (n618, o270)"""
    from shape import Face
    X=V0[:NS_]; Q=Face.toh(X); jw=np.clip(r.W[:NS_][:,IX['jaw']]*2-.6,0,1); hd=np.isin(TAG[:NS_],['head','lip','mouth']); lip=np.flatnonzero((np.asarray(TAG[:NS_])=='lip')&(jw>.5)); from scipy.spatial import cKDTree; dl=cKDTree(X[lip]).query(X)[0]/.00063
    fr=ss((118-Q[:,0])/50); up=5.*np.exp(-(dl/9)**2)*jw*fr*hd; dn=11.*ss((-Q[:,1]-50)/22)*jw*fr*hd*(1-np.exp(-(dl/9)**2)); D_=Q.copy(); D_[:,1]+=up-dn; d=Face.tom(D_)-X; La=lap(F[(F<NS_).all(1)],NS_)
    for _ in range(3): d=.5*d+.5*(La@d)
    return d
def bladetop(s):
    """blade carried up under load: its top edge stands proud of the back line just behind the neck (clip 696: 4 to 9 cm)"""
    X=V0[:NS_]; q=1 if s=='L' else -1; px=577-X[:,0]/K; py=565-X[:,2]/K; y=X[:,1]*q; along=px-(436+.32*(py-205)); a=np.exp(-(np.where(along<0,along/24,along/34))**2); w=a*np.exp(-((y-.040)/.026)**2)*(1-ss((py-222)/62))*np.isin(TAG,['body']); La=lap(F[(F<NS_).all(1)],NS_)
    for _ in range(5): w=.5*w+.5*(La@w)
    w/=w.max(); d=np.zeros((NS_,3)); d[:,2]=.036*w; d[:,1]=-.004*q*w; return d
def cpose(k):
    b,a=k.split(':'); a=float(a)
    if k in COMBO: return COMBO[k]
    if b=='flex': return {'l1':-11,'l2':-13,'l3':-13,'l4':-12,'t1':-9,'thorax':-5}
    if b=='ext': return {'l1':7,'l2':8,'l3':8,'l4':7,'t1':6,'thorax':4}
    return {b:a}
def activation(k,p):
    b,a=k.split(':'); a=float(a)
    if b[:4]=='fold': s=b[-1]; return float(_fold.factor(p.get('scap'+s,0)+p.get('arm'+s,0),p.get('fore'+s,0))['ABC'.index(b[4])])
    if k in COMBO: return float(np.prod([np.clip((p.get(q,0)/v-.35)/.65,0,1.05) for q,v in COMBO[k].items()]))
    if b in('flex','ext'):
        t=cpose(k); return float(np.clip(np.mean([p.get(q,0)/v for q,v in t.items()]),0,1.6))
    if b in GROUP: v=sum(p.get(c,0) for c,_ in GROUP[b])
    else: v=p.get(b,0)
    A=sorted([abs(q) for q in KEYA[b] if q*a>0]); v=v*np.sign(a); a=abs(a); i=A.index(a); lo=A[i-1] if i else 0.
    if v<=lo: return 0.
    if v<=a: return float((v-lo)/(a-lo))
    if i==len(A)-1: return float(min(v/a,1.10))
    return float(max(0,1-(v-a)/(A[i+1]-a)))
def fairmask():
    X=V0[:NS_]; px=np.stack([577-X[:,0]/K,565-X[:,2]/K],1); y=np.abs(X[:,1]); t=(1-ss((np.minimum(segd(px,(782,226),(808,276)),segd(px,(800,270),(796,335)))-14)/22))*(1-ss((y-.035)/.03))*np.isin(TAG,['rump','tail','body','hind']); a=(1-ss((segd(px,(414,286),(458,350))-20)/40))*np.isin(TAG,['body','fore']); k=(1-ss((segd(px,(716,352),(738,400))-16)/24))*np.isin(TAG,['body','hind']); return t,a,k
def fair(La,X,m,n,l=.55,u=-.58):
    """Taubin smoothing in the posed shape: takes out bunching without shrinking"""
    m=m[:,None]
    for _ in range(n): X=X+l*m*(La@X-X); X=X+u*m*(La@X-X)
    return X
def make_correctives(r):
    r.mush_setup(); Dl=[]; mt,ma,mk=fairmask()
    for k in CKEYS[:NSINGLE]:
        if k=='belly:1': Dl.append(belly()); continue
        if k[:7]=='tz_scap': Dl.append(bladetop(k[7])); continue
        if k[:5]=='twist': Dl.append(earstalk(k[5])); continue
        if k[:3]=='pin': Dl.append(earpin(k[3])); continue
        if k[:6]=='throat': Dl.append(throat()); continue
        if k in('breath:1','nostr:1'): Dl.append(breath() if k[0]=='b' else nostr()); continue
        M=fk(cpose(k)); X,T=r.lbs(M); Y=r.dm(M); b_=k.split(':')[0]
        if b_[:2]=='tl': Y[:NS_]=fair(r.La,Y[:NS_],mt,12)
        elif b_[:3]=='arm' or b_[:4]=='fore': Y[:NS_]=fair(r.La,Y[:NS_],ma*(V0[:NS_,1]*(1 if b_[-1]=='L' else -1)>0),90)
        elif b_[:3]=='tib' or b_[:3]=='fem': Y[:NS_]=fair(r.La,Y[:NS_],mk*(V0[:NS_,1]*(1 if b_[-1]=='L' else -1)>0),50)
        elif b_=='yaw_neckb': px_=np.stack([577-V0[:NS_,0]/K,565-V0[:NS_,2]/K],1); mn=(1-ss((segd(px_,(382,236),(404,330))-26)/48))*np.isin(TAG,['body','fore']); Y[:NS_]=fair(r.La,Y[:NS_],mn,220,.55,-.56)
        d=np.zeros((NS_,3)); d=np.linalg.solve(T[:NS_,:3,:3],(Y-X)[:NS_][...,None])[...,0]; d[np.linalg.norm(d,axis=1)<2e-4]=0
        if b_=='jaw': d=d+jawdepth(r)
        Dl.append(d)
    r.cor=(CKEYS[:NSINGLE],np.array(Dl,np.float32)); X0=V0[:NS_]; px=np.stack([577-X0[:,0]/K,565-X0[:,2]/K],1); wa=(1-ss((segd(px,(404,282),(462,362))-30)/46))*np.isin(TAG,['body','fore']); wc=(1-ss((segd(px,(690,330),(738,410))-26)/36))*np.isin(TAG,['body','hind'])
    for _ in range(6): wa=.5*wa+.5*(r.La@wa); wc=.5*wc+.5*(r.La@wc)
    for k in CKEYS[NSINGLE:]:
        if k[:4]=='fold':                                                # upper arm back, elbow bent (fold.py)
            s=k[5]; Y,M=_fold.solve(r,{b[:-1]:v for b,v in COMBO[k].items()},s); X=r.pose(COMBO[k])[0]; T=r.lbs(M)[1][:NS_,:3,:3]; Tt=T.transpose(0,2,1); d=np.linalg.solve(Tt@T+.02*np.eye(3),(Tt@(Y-X[:NS_])[...,None]))[...,0]; d[np.linalg.norm(d,axis=1)<2e-4]=0; Dl.append(d); continue
        X,M=r.pose(cpose(k)); T=r.lbs(M)[1]; sg=1 if k.split(':')[0][-1]=='L' else -1; hf=ss((X0[:,1]*sg+.004)/.012); Y=fair(r.La,X[:NS_],(wa if k[2]!='C' else wc)*hf,170,.55,-.563)
        if k[2]=='A':                                                    # crouch: the point of the elbow sinks into the chest skin instead of standing up as a lump (n116)
            we=np.exp(-(segd(px,(441,362),(452,346))/30)**2)*hf*np.isin(TAG,['body','fore'])
            for _ in range(60): Y=Y+.5*we[:,None]*(r.La@Y-Y)
            # skin between the raised elbow and the chest: the stretch is shared with the flank, and the skin lies on the ribs instead of hanging hollow
            wz=(1-ss((segd(px,(462,350),(500,352))-22)/62))*hf*np.isin(TAG,['body','fore'])*(1-.8*np.exp(-(segd(px,(441,362),(452,346))/16)**2))
            for _ in range(6): wz=.5*wz+.5*(r.La@wz)
            for it in range(320):
                Y=Y+.5*wz[:,None]*(r.La@Y-Y)
                if it%8==7: rib=np.interp(565-Y[:,2]/K,[200,260,300,320,340,358,372],[.070,.084,.089,.083,.064,.034,0.]); ty=np.maximum(Y[:,1]*sg,rib); Y[:,1]+=(wz**.5)*.8*(ty-Y[:,1]*sg)*sg*(Y[:,0]<.30)
            Y=fair(r.La,Y,wz**.5,14)
        d=np.linalg.solve(T[:NS_,:3,:3],(Y-X[:NS_])[...,None])[...,0]; d[np.linalg.norm(d,axis=1)<2e-4]=0; Dl.append(d)
    D_=np.array(Dl,np.float32); np.savez_compressed(D+'correct2a.npz',keys=np.array(CKEYS),D=D_,h=r.h); r.cor=(CKEYS,D_); return D_
if __name__=='__main__':
    import time; t=time.time(); r=Rig(True); print('weights',r.W.shape,'influences max',(r.W>0).sum(1).max(),time.time()-t); D_=make_correctives(r); print('correctives',len(CKEYS),'max mm',(np.linalg.norm(D_,axis=2).max(1)*1000).round(0).tolist(),time.time()-t)
