"""The coat: every spot is an object with its own place, size, outline and strength; left and right are sampled separately. No photo pixels.
coat.py [size]  -> data/spots2b.npz, tex/coat_<size>.png (RGB hair-root colour, A = 1 where fur grows, 0 on bare skin)"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import os; import numpy as np,cv2
from field import *; import build as BD, cage as cg
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,gaussian_filter
TEX=paths.TEX; SC=paths.WORK
# ---------------- regional rules: diameter mm, mean spacing mm, length/width, strength   (sizes measured on n618, n151; see spotstat)
SPOT_G=[((350,160,0),(8,15,1.7,.95)),((385,175,0),(9,16,2.0,.95)),((425,198,0),(11,18,2.0,.95)),((470,210,0),(13,21,1.6,1)),((520,214,0),(15,24,1.35,1)),((600,206,0),(16.5,26,1.3,1)),((690,190,0),(16.5,26,1.3,1)),((760,205,0),(16,25,1.45,1)),((790,235,0),(15,25,1.5,1)),
 ((350,195,60),(9,20,1.5,.95)),((385,225,75),(10.5,22,1.55,1)),((420,235,85),(12.5,23,1.5,1)),((345,235,30),(8,19,1.3,.95)),((338,240,0),(10.5,21,1.2,.95)),((315,190,0),(10,20,1.2,.95)),((365,270,60),(12,23,1.4,1)),((355,285,0),(12,23,1.3,.9)),((372,325,0),(11,28,1.3,.7)),((385,310,60),(13,28,1.4,.95)),
 ((420,265,85),(14.5,26,1.4,1)),((420,320,90),(16,28,1.45,1)),((455,340,70),(15,30,1.3,.9)),
 ((490,235,80),(17,28,1.3,1)),((500,280,90),(18.5,31,1.25,1)),((500,325,75),(18,33,1.3,.92)),((500,352,20),(16,36,1.3,.75)),((570,235,85),(18.5,30,1.25,1)),((580,275,88),(20,33,1.25,1)),((580,320,60),(18,36,1.35,.85)),((580,336,0),(14,40,1.2,.55)),((640,225,70),(18.5,30,1.25,1)),((640,260,70),(19.5,32,1.3,1)),((645,293,25),(17,36,1.3,.75)),((665,293,0),(13,46,1.2,.4)),
 ((700,225,75),(19,31,1.3,1)),((700,270,88),(21,34,1.35,1)),((750,240,75),(19,31,1.4,1)),((705,320,88),(21.5,35,1.35,1)),((755,290,75),(20,34,1.4,1)),((745,330,60),(20,36,1.3,.95)),((720,310,20),(18,46,1.5,.7))]
SPOT_L={'fore':[((430,355,90),(16,28,1.45,1)),((430,385,75),(15,27,1.5,1)),((433,425,70),(13,25,1.45,1)),((432,465,65),(11.5,23,1.35,1)),((430,500,62),(9,19,1.3,.95)),((425,528,60),(6.5,16,1.2,.85)),((400,550,50),(4.2,13,1.2,.8)),((430,400,30),(12,33,1.3,.75)),((430,470,30),(9,28,1.3,.6))],
 'hind':[((700,345,90),(21,34,1.35,1)),((700,380,80),(18.5,31,1.35,1)),((712,420,75),(16,29,1.35,1)),((718,455,70),(13,26,1.3,1)),((712,495,65),(9.5,22,1.3,.95)),((692,530,60),(6,19,1.2,.75)),((655,550,50),(4.2,14,1.2,.75)),((710,370,30),(17,44,1.4,.75)),((716,450,30),(11,32,1.3,.55))]}
# face, traced as coordinates in head px (s,h,|y|) by casting photo points onto the model (o207, o46), then shifted by hand and by a random few px
TEAR=dict(L=[(98,63,38,6.4),(90,56,34.5,4.9),(77,46,33.5,2.8),(71,36,35,2.5),(69,27,38,2.5),(70,17,41,2.8),(73,7,44.5,3.3),(76,-3,47,3.9),(77,-13,49.5,4.6),(76,-23,51.5,5.6),(76,-32,52,6.9),(78,-41,52,7.6)],R=[(98,63,38,6.2),(91,56,34.5,4.7),(79,47,34,2.6),(71,37,35,2.3),(68,28,37.5,2.3),(68,18,40.5,2.6),(71,8,44,3.0),(75,-2,47,3.6),(77,-12,49,4.3),(77,-22,51,5.2),(77,-31,51.5,6.4),(79,-40,51,7.2)])
TEND=dict(L=[(77,-33,52,7.2),(88,-37,55,6.6),(100,-38,58,4.8),(113,-38,62,2.4)],R=[(78,-32,52,6.6),(90,-37,55,6.4),(103,-38,58,4.4),(115,-37,62,2.0)])      # the lower end runs back along the mouth corner (o47, n151)
STRIPE=dict(L=[[(126,78,68,2.3),(133,76,72,1.9),(141,73,76,1.0)],[(155,67,83,2.9),(161,64.5,85,3.4)],[(174,56,91,3.5),(178,53,92,2.8)],[(190,46,95,2.6),(193,44,96,3.0)],[(204,33,97,2.5),(206,32,97,2.6)]],R=[[(126,77,68,2.2),(134,75,73,1.7),(139,73,75,.9)],[(151,68,81,2.5),(158,64.5,84,3.5)],[(170,59,89,2.7),(172,58,90,2.8)],[(183,50,93,3.4),(188,47,94,2.6)],[(200,37,96,2.4),(202,35,97,2.7)]])
BROW=dict(L=[(73,104,35,1.6),(74,97,36.5,2.2),(76,90,38,1.5)],R=[(74,103,35.5,1.8),(74.5,97,37.3,2.3),(77,91,39,1.6)])
HSPOT=[((90,122,10),(4.6,7.2,1.5,1)),((110,136,20),(5.6,7.8,1.5,1)),((140,143,20),(6.2,8.4,1.5,1)),((180,145,30),(6.6,10,1.5,1)),((240,148,20),(7.5,14,1.6,1)),((120,122,55),(5.0,8.4,1.5,1)),((160,125,70),(6,9.8,1.5,1)),((210,120,85),(6.5,13.5,1.5,.95)),
 ((112,26,60),(1.9,7.0,1.3,.55)),((128,26,67),(2.6,7.2,1.4,.8)),((150,35,80),(4.9,10,1.4,1)),((170,10,85),(7.0,11.8,1.4,1)),((200,-20,92),(9.8,13.6,1.35,1)),((235,10,95),(10.6,15.4,1.4,1)),((240,-45,88),(11,16,1.4,1)),((160,-30,80),(6.4,11.8,1.3,1)),((190,60,88),(5.6,11.5,1.4,1)),((225,70,90),(8,13.5,1.5,1)),((130,10,72),(3.0,8.5,1.4,.95)),((200,-80,30),(9,18,1.25,.95)),((150,-80,10),(5,40,1.2,.1))]
# hair tips from outside a spot lie over its edge, so a spot must be drawn larger than it looks on a photo
def _g(x,y): return 1.04+.18*float(np.clip((x-440)/60,0,1))+.06*float(np.clip((y-300)/60,0,1))
SPOT_G=[(p,(v[0]*_g(*p[:2]),v[1]*.80,1+(v[2]-1)*.75,1-(1-v[3])*.5)) for p,v in SPOT_G]; SPOT_L={k:[(p,(v[0]*(1.33 if k=='fore' else 1.26)*(1.22 if p[1]>450 else 1.),v[1]*(.88 if p[1]<440 else 1.04),1+(v[2]-1)*.8,1-(1-v[3])*.6)) for p,v in q] for k,q in SPOT_L.items()}
def rng(k): return np.random.RandomState(k)
class Spots:
    """arrays: c centre (m), t axis along, b axis across, ra, rb radii (mm), k strength, h harmonics (3 amplitude + 3 phase), hl head flag"""
    def __init__(s): s.r=[]
    def add(s,c,t,n,ra,rb,k,R,rag=1.): 
        b=np.cross(n,t); b/=np.linalg.norm(b)+1e-9; a=R.randn(4)*np.array([.055,.045,.018,.0]); s.r.append(np.r_[c,t,b,n,ra,rb,k,a,R.uniform(0,2*np.pi,4),rag])
    def arr(s): return np.array(s.r)
SURF=cKDTree(V); FUR=None
def comb():
    global FUR
    if FUR is None: FUR=np.load(D+'fur2b.npz')
    return FUR['dir']
def snap(p): i=SURF.query(p)[1]; return V[i]+0*N[i],i
def place():
    S_=Spots(); dr=comb(); A=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); A=np.linalg.norm(A,axis=1)/2; ft=TAG[F]
    P3=np.stack([px,py,ya/K],1); G=np.zeros((NS,4)); body=np.isin(TAG,['body','rump']); cv=lambda L:[((a,b,c/(K*1000)),v) for (a,b,c),v in L]
    G[body]=gather(cv(SPOT_G),None,24,P3[body],.7)
    for k in('fore','hind'): m=np.isin(TAG,[k,k+'toe']); G[m]=gather(cv(SPOT_L[k]),None,13,P3[m],.5)
    hd=(TAG=='head'); Qq=Q*[1,1,0]+np.abs(Q)*[0,0,1]; G[hd]=gather([((a,b,c),v) for (a,b,c),v in HSPOT],None,16,Qq[hd]); BL=[np.array(q)[:,:3] for st in(TEAR,BROW) for q in st.values()]+[np.array(q)[:,:3] for sd in 'LR' for q in STRIPE[sd]]; BL=np.concatenate([np.linspace(a,b,6) for B__ in BL for a,b in zip(B__[:-1],B__[1:])]); near=cKDTree(BL).query(Qq)[0]<9; s0,h0,y0=Qq.T; HOK=hd&~near&(((h0>98+.10*y0)&(s0>74+.10*y0)&((y0>5)|(s0>120)))|((s0>112)&(h0<50)&(h0>-56))|((s0>160)&(h0<62))|(s0>180))&(np.linalg.norm(V[:,:3]*[1,0,1]+np.abs(V)*[0,1,0]-np.load(BD.OUT)['earc'],axis=1)>.036)
    seg={}
    for side,sgn,seed in(('L',1,11),('R',-1,47)):
        R=rng(seed); q=(V[F][:,:,1].mean(1)*sgn>0)&np.isin(ft,['body','rump','fore','hind','head']).all(1); hs=Q[F].mean(1); q&=~((ft=='head').any(1)&~HOK[F].all(1)); f=np.flatnonzero(q); p=A[f]/A[f].sum(); n=110000; i=f[R.choice(len(f),n,p=p)]; w=R.uniform(size=(n,2)); u,v=w[:,:1],w[:,1:]; bl=[(1-u)*(1-v),u*(1-v),u*v,(1-u)*v]; X=sum(b*V[F[i,k]] for k,b in enumerate(bl)); g=sum(b*G[F[i,k]] for k,b in enumerate(bl)); nn=sum(b*N[F[i,k]] for k,b in enumerate(bl)); t=sum(b*dr[F[i,k]] for k,b in enumerate(bl)); t-=(t*nn).sum(1,keepdims=True)*nn; t/=np.linalg.norm(t,axis=1,keepdims=True)
        # dart throwing with a local spacing, tighter across the hair than along it
        ac=[];cell={}; cs=.030
        for j in range(n):
            s_=g[j,1]*.93e-3*(.95+.1*w[j,0]); c=tuple(np.floor(X[j]/cs).astype(int)); ok=True
            for dx in(-1,0,1):
                for dy in(-1,0,1):
                    for dz in(-1,0,1):
                        for m in cell.get((c[0]+dx,c[1]+dy,c[2]+dz),()):
                            d=X[j]-X[m]; al=d@t[j]; d2=d@d-al*al*.38
                            if d2<s_*s_ and nn[j]@nn[m]>-.2: ok=False;break
                        if not ok:break
                    if not ok:break
                if not ok:break
            if ok: ac.append(j); cell.setdefault(c,[]).append(j)
        ac=np.array(ac); mid=np.abs(X[ac,1])<.004
        for j in ac:
            d,sp_,e,k=g[j]; sz=np.exp(R.randn()*.14)*(1 if R.rand()>.13 else .55); e=max(1,e*np.exp(R.randn()*.13)); an=R.randn()*.30; b=np.cross(nn[j],t[j]); tt=t[j]*np.cos(an)+b*np.sin(an); k=k*np.clip(1-abs(R.randn())*.04,.35,1)*(1 if sz>.4 else .8); S_.add(X[j],tt,nn[j],d*.545*sz*np.sqrt(e),d*.545*sz/np.sqrt(e),k,R)
        # small marks in the gaps (n66: every third gap holds a faint one)
        T_=cKDTree(X[ac]); r=T_.query(X)[0]*1e3; c2=np.flatnonzero((r>g[:,1]*.50)&(r<g[:,1]*.9)&(g[:,0]>9)); R.shuffle(c2); kept=[]
        for j in c2:
            if len(kept)>=.55*len(ac): break
            if all(np.linalg.norm(X[j]-X[m])>.022 for m in kept[-400:]): kept.append(j); d,e=g[j,0],g[j,2]; S_.add(X[j],t[j],nn[j],d*R.uniform(.12,.22)*1.3,d*R.uniform(.10,.17),R.uniform(.35,.9)*g[j,3],R,1.3)
        seg[side]=(len(ac),len(kept))
        # inner legs: short bars across the leg (n106, n618 far leg)
        for reg,pts in(('fore',[(436,372,.045,12),(430,396,.044,11.5),(436,420,.043,10.5),(431,446,.042,9)]),('hind',[(712,352,.040,14),(706,384,.044,13.5),(712,412,.045,11)])):
            for x_,y_,yy,ln in pts:
                p0=np.array([(577-x_-R.uniform(-4,4))*K,0,(565-y_-R.uniform(-5,5))*K]); m=np.flatnonzero(np.isin(TAG,[reg,'body'])&(V[:,1]*sgn>0)&(N[:,1]*sgn<-.45)); i_=m[np.argmin(((V[m]-p0)**2*[1,0,1]).sum(1))]; t_=np.cross(N[i_],dr[i_]); t_/=np.linalg.norm(t_); S_.add(V[i_],t_*np.cos(.2*R.randn())+dr[i_]*np.sin(.2*R.randn()),N[i_],ln*R.uniform(.9,1.25),ln*R.uniform(.28,.38),R.uniform(.85,1),R)
        # forehead, crown, cheeks, whisker rows
        for r_ in range(5):
            for c_ in range(6-(r_==4)):
                s_=26+c_*8.5+r_*2.2+R.randn()*.9; h_=-13-r_*6.2-c_*1.6+R.randn()*.7; p0=Face.tom(np.array([[s_,h_,sgn*(24+c_*4.3)]]))[0]; c,i_=snap(p0); S_.add(c,dr[i_],N[i_],R.uniform(1.1,1.5),R.uniform(.8,1.1),R.uniform(.40,.65),R,.5)
    S=S_.arr(); drop=np.zeros(len(S),bool); m_=np.sqrt(S[:,12]*S[:,13]); big=np.flatnonzero(m_>2.)                                 # keep neighbours apart: 1 in 25 pairs may still touch (n66, n618)
    T_=cKDTree(S[big,:3]); pr=[(big[a],big[b]) for a,b in T_.query_pairs(.045)]; R=rng(77); rad=lambda i,u:1/np.sqrt((u@S[i,3:6]/S[i,12])**2+(u@S[i,6:9]/S[i,13])**2+(u@S[i,9:12]/m_[i])**2)
    for it in range(3):
        for a,b in pr:
            if drop[a] or drop[b] or S[a,9:12]@S[b,9:12]<.2 or ((a*7919+b*104729)%25==0): continue
            u=S[b,:3]-S[a,:3]; d=np.linalg.norm(u)*1e3; u=u/(d*1e-3+1e-9); ra,rb=rad(a,u),rad(b,u); g_=.13*(ra+rb)+.4; f=(d-g_)/(ra+rb)
            if f<1:
                if f<.66: drop[a if m_[a]<m_[b] else b]=True; continue
                S[a,12:14]*=f; S[b,12:14]*=f; m_[a]*=f; m_[b]*=f
    S=S[~drop]; print('spots',seg,len(S),'dropped',int(drop.sum())); return S
_sf={}
def onface(P_):
    '''lateral position of the skin at a given (s,h)'''
    if not _sf: k=np.isin(TAG,['head','lip'])&(V[:,1]>0)&(N[:,1]>.12)&(Q[:,0]<190); _sf.update(T=cKDTree(Q[k][:,:2]),y=Q[k][:,2])
    d,i=_sf['T'].query(P_[:,:2],k=4); w=1/(d+.5); P_[:,2]=(w*_sf['y'][i]).sum(1)/w.sum(1); return P_
def strokes(Qh,pts,wide=1.):
    """signed distance (head px) to a tapered polyline (s,h,y,halfwidth), and the position along it"""
    P_=np.array(pts,float); P_[1:]=onface(P_[1:]) if len(P_)>4 else P_[1:]; C=np.concatenate([CubicSpline(np.arange(len(P_)),P_)(np.linspace(0,len(P_)-1,len(P_)*8))]) if len(P_)>2 else np.linspace(P_[0],P_[-1],16); d,i=cKDTree(C[:,:3]).query(Qh,distance_upper_bound=40); i=np.minimum(i,len(C)-1); return d-C[i,3]*wide,i/len(C)
def lerp(a,b,w): return a+(b-a)*w[:,None]
C8=lambda *c:np.array(c,float)/255
TAN=C8(222,193,158); DEEP=C8(204,166,124); PALE=C8(233,214,188); CREAM=C8(240,228,207); WHITE=C8(242,235,221); BLK=C8(14,11,11); BRN=C8(84,52,30)
def evaluate(X,Nn,Qs,meta,hair,low,S_):
    """X rest positions, Qs head px (signed y), meta dict of per-point fields, hair = streak noise -1..1 along the hair, low = low-frequency noise"""
    n=len(X); sgn=np.where(X[:,1]<0,-1.,1.); Qa=Qs.copy(); Qa[:,2]=np.abs(Qa[:,2]); pxx=577-X[:,0]/K; pyy=565-X[:,2]/K; tg=meta['tag']; th=meta['theta']/np.pi; u=meta['u']; col=np.tile(TAN,(n,1)); G=lambda P_,sg_:np.exp(-((Qa-np.array(P_,float))**2/np.array(sg_,float)**2).sum(1)/2)
    B_=meta['wbody'];FL=meta['wleg'];HD=meta['whead'];TL=meta['wtail'];EA=meta['wear'];EI=meta['wearin']
    ny=Nn[:,1]*sgn; nz=Nn[:,2]
    # trunk: deep along the spine, tan on the side, cream low, white below
    t_=th+.030*low; c=lerp(col,np.tile(DEEP,(n,1)),.80*np.exp(-(t_/.20)**2)); c=lerp(c,np.tile(PALE,(n,1)),ss((t_-.41)/.26)*.85); c=lerp(c,np.tile(WHITE,(n,1)),ss((t_-.60)/.18)); front=ss((372-pxx+.25*(pyy-250))/50); c=lerp(c,np.tile(CREAM,(n,1)),front*ss((t_-.46)/.22)*.8); col=np.where((B_>.001)[:,None],c,col)
    # legs: tan outside, pale inside and behind; warm paws; dark brown back of the hind foot
    c=np.tile(TAN,(n,1)); c=lerp(c,np.tile(C8(226,211,190),(n,1)),ss((-ny+.18+.1*low)/.65)*.82*ss((530-pyy)/60)); c=lerp(c,np.tile(CREAM,(n,1)),.35*ss((pyy-330)/40)*ss((ny*0+.6-np.abs(ny))/.6)); up=ss((360-pyy)/50); c=lerp(c,np.tile(TAN,(n,1)),.6*up*ss((ny-.1)/.5)); paw=ss((pyy-505)/40); c=lerp(c,np.tile(C8(208,175,136),(n,1)),.65*paw)
    hind=meta['whind']; nb=-Nn[:,0]; ax=np.interp(pyy,[440,470,500,530,560],[0,.25,.9,1,.8]); c=lerp(c,np.tile(C8(92,60,38),(n,1)),hind*ax*ss((nb-.05+.25*low+.1*hair)/.55)*.85); fw=meta['wfore']; ax=np.interp(pyy,[485,505,530,560],[0,.4,.8,.8]); c=lerp(c,np.tile(C8(110,78,52),(n,1)),fw*ax*ss((nb-.25+.2*low)/.5)*.55); w=ss(FL); col=col*(1-w[:,None])+c*w[:,None]
    # tail
    f=meta['tailf']; do=meta['taildor']; c=lerp(np.tile(TAN,(n,1)),np.tile(DEEP,(n,1)),.55*ss(do)*(1-ss((f-.4)/.3))); c=lerp(c,np.tile(WHITE,(n,1)),ss((-do+.15)/.8)*(.55+.45*ss((f-.3)/.3))); c=lerp(c,np.tile(WHITE,(n,1)),.9*ss((f-.45)/.25)); c=lerp(c,np.tile(WHITE,(n,1)),ss((f-.965)/.012)); w=TL; col=col*(1-w[:,None])+c*w[:,None]
    # head
    s,h,y=Qa.T; mid=np.exp(-(y/13)**2); c=np.tile(C8(209,172,135),(n,1)); top=ss((h-88)/40); c=lerp(c,np.tile(C8(166,133,104),(n,1)),.85*top); c=lerp(c,np.tile(C8(196,146,104),(n,1)),.62*ss((34-y+.15*(h-60))/26)*ss((h+4)/18)*ss((s-8)/20)*(1-top)); c=lerp(c,np.tile(C8(162,112,75),(n,1)),.55*np.exp(-(y/7)**2)*ss((h-55)/25)*ss((150-s)/40)); c=lerp(c,np.tile(C8(150,120,96),(n,1)),.55*ss((22-s)/12)*ss((h-2)/6))
    c=lerp(c,np.tile(C8(226,203,174),(n,1)),.35*ss((52-h)/40)*ss((s-85)/30)); c=lerp(c,np.tile(C8(230,211,186),(n,1)),.75*ss((3-h+.25*(y-30))/20)*ss((s-5)/12)); c=lerp(c,np.tile(WHITE,(n,1)),ss((-24-h+.10*(s-60)+5*low)/18)); c=lerp(c,np.tile(WHITE,(n,1)),.80*ss((8-h)/34)*ss((s-104)/30)*ss((262-s)/40))
    c=lerp(c,np.tile(C8(237,221,196),(n,1)),np.clip(.85*G((106,49,54),(13,6,10))+.62*G((88,38,42),(8,12,7)),0,.70)); c=lerp(c,np.tile(C8(226,206,178),(n,1)),np.clip(.80*G((106,93,51),(15,8,12))+.45*G((126,90,67),(14,7,10)),0,.72)); c=lerp(c,np.tile(C8(216,170,120),(n,1)),.45*G((150,40,78),(26,16,14))); c=lerp(c,np.tile(WHITE,(n,1)),np.clip(.9*G((16,-34,8),(10,9,14)),0,.8))
    nb_=ss((s-235)/60); c=lerp(c,lerp(np.tile(TAN,(n,1)),np.tile(DEEP,(n,1)),.8*np.exp(-(y/45)**2)*ss((h-60)/40)),nb_*ss((h-0)/50)); w=HD; col=col*(1-w[:,None])+c*w[:,None]
    # ears (n151, n618, o47; inside n107, o46): the back is one black ellipse with a thin pale rim, the front and outer edge tan; inside buff with pale streaks and a dark canal
    dr=meta['eardr']; an=meta['earang']; bk=meta['earback']; c=np.tile(C8(212,177,138),(n,1)); c=lerp(c,np.tile(C8(233,220,200),(n,1)),ss((5.5-dr+1.5*hair)/3)*.85); c=lerp(c,np.tile(C8(22,18,18),(n,1)),.98*ss((dr-3.6-1.4*hair-1.0*low)/2.4)*ss((bk-.24+.10*hair)/.20)*ss((s-270)/10)*ss((h-6+5*hair+4*low)/10)); w=EA; col=col*(1-w[:,None])+c*w[:,None]
    c=np.tile(C8(214,184,146),(n,1)); c=lerp(c,np.tile(C8(238,224,200),(n,1)),ss((.35+hair)/.5)*.60); c=lerp(c,np.tile(C8(140,110,84),(n,1)),.62*ss((dr-12)/9)*np.exp(-((y-86)/22)**2-((h-92)/26)**2)); c=lerp(c,np.tile(C8(226,200,164),(n,1)),.8*ss((5-dr)/3)); w=EI; col=col*(1-w[:,None])+c*w[:,None]
    # slow patchiness and fine ticking
    col=col*(1+.055*low[:,None])*(1+(.105*hair)[:,None]*np.array([.9,1,1.12]))
    # ---- spots
    m=np.zeros(n); T_=cKDTree(S_[:,:3]); dd,ii=T_.query(X,k=7,distance_upper_bound=.048,workers=4)
    for k in range(7):
        ok=np.isfinite(dd[:,k]); i=ii[ok,k]; s_=S_[i]; q=X[ok]-s_[:,:3]; a=(q*s_[:,3:6]).sum(1)*1e3; b=(q*s_[:,6:9]).sum(1)*1e3; c_=(q*s_[:,9:12]).sum(1)*1e3; al=np.arctan2(b/s_[:,13],a/s_[:,12]); rr=1+s_[:,15]*np.cos(2*al+s_[:,19])+s_[:,16]*np.cos(3*al+s_[:,20])+s_[:,17]*np.cos(5*al+s_[:,21])+s_[:,18]*np.cos(8*al+s_[:,22]); e=np.sqrt((a/s_[:,12])**2+(b/s_[:,13])**2+(c_/(1.6*s_[:,12]))**2)/rr; rm=np.sqrt(s_[:,12]*s_[:,13]); d_=(e-1)*rm; rag=np.minimum(.5,.06*rm+.12)*s_[:,23]; v=s_[:,14]*ss((.75-(d_+rag*hair[ok])/.9)/1.5); m[ok]=np.maximum(m[ok],v*((Nn[ok]*s_[:,9:12]).sum(1)>-.1))
    m*=1-TL; m*=1-EA*0.999; m*=1-EI
    # face lines: one side at a time
    for sd,sg_ in(('L',1),('R',-1)):
        k=(sgn==sg_)&(HD>.5)&(Qa[:,0]<260); q=Qa[k]
        if not k.any(): continue
        hh=hair[k]; put=lambda d,s0,rg:m.__setitem__(k,np.maximum(m[k],s0*ss((.5-(d+rg*hh)/1.6))))
        d,t=strokes(q,TEAR[sd],1.5); put(np.where(meta['wlow'][k]>.4,9.,d),1.,.55)
        d,t=strokes(q,TEND[sd],1.3); put(np.where(meta['wlow'][k]>.6,9.,d),1.,.8)
        for st in STRIPE[sd]: d,t=strokes(q,st,1.6); put(d,1.,.8)
        d,t=strokes(q,BROW[sd],1.15); put(d,.95,1.0)
    k=(HD>.5)&(Qa[:,0]<190); w=np.interp(Qa[k,1],[60,85,125,150],[.7,1.5,1.9,1.6]); m[k]=np.maximum(m[k],.85*ss((w-Qa[k,2]+.8*hair[k]+.5)/1.6)*ss((Qa[k,1]-72)/14)*ss((165-Qa[k,0])/25))
    # lid rims (short black hair and bare skin), lip line, black patch behind the lower lip, nose leather
    ed=meta['liddeg']; rim=sdp(ed,BD.LIDOUT)*.44; dm=meta['dmar']; rim=np.minimum(np.maximum(rim,dm-13),dm-1.2); lidm=ss((.5-(rim+.35*hair)/1.3))*(dm<16); m=np.maximum(m,lidm)
    dl=meta['dlip']; m=np.maximum(m,HD*meta['wlow']*ss((4.2-dl+1.2*hair)/3)*ss((20-y)/9)*ss((48-s)/8)*.07); cen=.25+.75*ss((26-y)/10); m=np.maximum(m,HD*ss((2.0-dl+.5*hair)/1.5)*.72*(.12+.88*ss((24-y)/14))*(s>12)*(1-meta['wlow'])); lowl=meta['wlow']; m=np.maximum(m,HD*lowl*ss((2.4-dl+.6*hair)/1.4)*ss((s-62)/16)*.28); m=np.maximum(m,HD*lowl*ss((1.4-dl+.5*hair)/1.2)*(.10+.22*ss((s-62)/20)))
    nw=np.exp(-((s-4)/24)**2)*ss((22-h)/14)*ss((h+40)/14); y_=y/(1-.10*nw); h_=(h+.63*nw)/(1-.07*nw)     # undo the nose narrowing of build.py
    le=np.maximum(sdp(np.stack([y_,h_],1),BD.LEATHER),sdp(np.stack([s,h_],1),BD.LSIDE)); ph=BD.capsule(np.c_[y_,h_,s*0],(0,-24,0),(0,-33,0),.9,.35); lea=(np.minimum(le,ph)); lm=ss(.5-lea/1.6)*(HD>.5)*(s<48)
    col=lerp(col,np.tile(C8(112,106,102),(n,1)),(HD>.5)*(s<60)*ss((3.6-lea+1.5*hair)/4)*ss((h+14)/8)*.85); col=lerp(col,np.tile(C8(176,170,163),(n,1)),(HD>.5)*(s<60)*ss((3.0-lea+1.2*hair)/3.5)*ss((-6-h)/8)*.8); out=col*(1-m[:,None])+m[:,None]*(BLK+(BRN-BLK)*np.clip(.55*(1-m)+.10*(hair+.3),0,1)[:,None]); fur=np.ones(n); out=out*(1-lm[:,None])+lm[:,None]*(C8(40,35,35)*(1+.14*low[:,None])); fur*=1-lm; bl=ss((3.2-dm)/1.5)*(dm<16); out=out*(1-bl[:,None])+bl[:,None]*C8(24,19,18); fur*=1-bl
    # tail pattern: free spots, then pairs that join into rings, black bands and a white tip
    if (TL>0).any():
        k=TL>0; m2=tailpat(f[k],do[k],meta['tailside'][k],hair[k],low[k]); out[k]=out[k]*(1-(m2*TL[k])[:,None])+(m2*TL[k])[:,None]*(BLK+(BRN-BLK)*np.clip(.5*(1-m2)+.08*(hair[k]+.3),0,1)[:,None])
    # pads
    pd=meta['pad']; out=out*(1-pd[:,None])+pd[:,None]*C8(58,48,45); fur*=1-pd; mo=meta['mouth']; out=out*(1-mo[:,None])+mo[:,None]*C8(38,28,28); fur*=1-mo; return np.clip(out,0,1),np.clip(fur,0,1),m
def sdp(q,P_):
    out=np.full(len(q),60.); lo,hi=P_.min(0)-40,P_.max(0)+40; k=((q>lo)&(q<hi)).all(1); out[k]=BD.sdpoly(q[k],P_) if k.any() else 0; return out
RINGS=[(.560,.016,.55),(.622,.019,.74),(.684,.026,.92),(.752,.021,1.),(.812,.032,1.),(.876,.020,1.),(.934,.034,1.)]
def tailpat(f,do,sd,hair,low):
    """f 0 root..1 tip, do = 1 on top .. -1 below, sd = sideways -1..1"""
    a=np.arctan2(sd,do); m=np.zeros(len(f)); R=rng(5); L=.86                    # tail length m
    for i,(fc,hw,cl) in enumerate(RINGS):                                     # cl: how far round the ring closes
        wob=.006*np.sin(a*1+R.uniform(0,6))+.004*np.sin(2*a+R.uniform(0,6)); reach=np.pi*cl; e=np.abs(a-R.uniform(-.15,.15)); w=hw*(1-.45*(e/np.pi)**2)*(1 if cl>.99 else np.clip((reach-e)/.5,-1,1)); gap=1-.9*np.exp(-(a/.16)**2)*(cl<.7); m=np.maximum(m,ss((w*gap-np.abs(f-fc-wob)+.0022*hair)/.0035+.2))
    # spots in five loose rows, larger towards the rings
    rows=[(-2.1,.030),(-1.25,.012),(-.42,.024),(.42,.010),(1.25,.028),(2.1,.014)]
    for a0,off in rows:
        x=off
        while x<.545:
            r=np.interp(x,[0,.25,.55],[9.0,10.5,12.0])*np.exp(R.randn()*.13); ra=r*R.uniform(1.0,1.45); ac=a0+R.randn()*.12; rad=np.interp(x,[0,.1,.6],[42,26,24]); da=(a-ac+np.pi)%(2*np.pi)-np.pi; e=np.sqrt(((f-x)*L*1e3/ra)**2+(da*rad/r)**2)*(1+.09*np.cos(3*np.arctan2(da*rad,(f-x)*L*1e3)+R.uniform(0,6))); m=np.maximum(m,ss((.6-((e-1)*r+.9*hair)/1.0)/1.4)*(1 if abs(a0)<2 else .7)); x+=np.interp(x,[0,.55],[.034,.043])*R.uniform(.88,1.18)
    return m
def vertex_meta():
    """fields that are interpolated from the vertices"""
    M={}; tg=TAG; smooth=lambda w,n:[w:=.5*w+.5*(La@w) for _ in range(n)][-1]
    M['whead']=smooth(np.isin(tg,['head','nose','lip','lid','lidin','mouth']).astype(float),2); u=UVP[:,0]; M['whead']=np.where(np.isin(tg,['head','nose','lip','lid','lidin','mouth']),1.,0.)*(1-ss((Q[:,0]-268)/40)); M['wleg']=smooth(np.isin(tg,['fore','hind','foretoe','hindtoe','dew']).astype(float),14); M['whind']=np.isin(tg,['hind','hindtoe']).astype(float); M['wfore']=np.isin(tg,['fore','foretoe','dew']).astype(float); M['wtail']=smooth((tg=='tail').astype(float),1); M['wear']=smooth((tg=='ear').astype(float),1)*np.isin(tg,['ear']); M['wearin']=(tg=='earin').astype(float); M['wbody']=np.isin(tg,['body','rump','head']).astype(float)
    th=np.where((tg=='body')|(tg=='head'),UVP[:,1],0.); isl=np.isin(tg,['rump']); S=Surf(); uu=np.linspace(16,NS_,600); T,B_=S.T(uu),S.B(uu); xt=T[:,0]; zt=np.interp(V[:,0],xt[::-1],T[::-1,1]); zb=np.interp(V[:,0],B_[::-1,0],B_[::-1,1]); tz=np.clip((zt-V[:,2])/(zt-zb+1e-6),0,1); th2=np.arccos(1-2*tz); use=isl|((tg=='body')&(px>735)); th=np.where(use,th2,th); th=np.where(np.isin(tg,['fore','hind']),np.pi*.45,th); th=np.where(isl|((tg=='body')&(px>735)),np.minimum(th,np.pi*(.52+.16*ss((.03-ya)/.02))),th); M['theta']=smooth(th,30); M['u']=u
    ec=Z['earc']; X=V*np.stack([0*sg+1,sg,0*sg+1],1); r=np.linalg.norm(X-ec,axis=1)/.058; from earmap import earmap; M['eardr'],M['earang'],M['earback'],_=earmap(V,F,TAG,N,Q)
    M['tailf']=np.where(tg=='tail',np.clip(UVP[:,0],0,1),0); a=np.where(tg=='tail',UVP[:,1],0.)
    M['taildor']=np.where(tg=='tail',np.cos(a),0); M['tailside']=np.where(tg=='tail',np.sin(a)*sg,0)
    hd=np.isin(tg,['head','nose','lip','lid','lidin','mouth']); lp=np.flatnonzero((tg=='lip')|((tg=='mouth')&((La@(np.isin(tg,['head','nose','lip'])).astype(float))>.2))); d=np.full(NS,99.); d[hd]=cKDTree(V[lp]).query(V[hd])[0]*1e3; M['dlip']=d; M['mouth']=(tg=='mouth').astype(float); aux=Z['aux']; jw=np.load(D+'weights2a.npz')['W'][:NS]; import rig; M['wlow']=np.clip(jw[:,rig.IX['jaw']]*2-.6,0,1)*hd
    return M
NS_=NH+len(BODY)-1
def interp_all(VM,fi,bu,bv):
    b=np.stack([(1-bu)*(1-bv),bu*(1-bv),bu*bv,(1-bu)*bv],1); q=F[fi]; I=lambda A:(A[q]*(b[...,None] if A.ndim==2 else b)).sum(1); return I,{k:I(v) for k,v in VM.items()}
def padfield(X):
    x=X*np.stack([0*X[:,0]+1,np.where(X[:,1]<0,-1.,1.),0*X[:,0]+1],1); out=np.zeros(len(X)); k=x[:,2]<.026; q0=x[k]; best=np.full(len(q0),9.)
    for I in Z['toes']:
        for t in I: b,fw,lt,ln=t[:3],t[3:6],t[6:9],t[9]; q=q0-b; near=np.hypot(q[:,0],q[:,1])<.075; e=np.hypot((q@fw-ln*.58)/(ln*.33),(q@lt)/.0066); best=np.where(near,np.minimum(best,(e-1)*6.5),best)
        c=np.mean([t[:3] for t in I],0); q=q0-c; g=lambda cx,cy,rx,ry:(np.hypot((q[:,0]-cx)/rx,(q[:,1]-cy)/ry)-1)*min(rx,ry)*1e3; e=smin(smin(smin(g(-.012,0,.0105,.0155),g(-.0225,.0125,.0080,.0085),2.5),g(-.0225,-.0125,.0080,.0085),2.5),g(-.0245,0,.0085,.0080),1.6); near=np.hypot(q[:,0],q[:,1])<.075; best=np.where(near,np.minimum(best,e),best)
    out[k]=ss(.5-best/1.6)*ss((.024-q0[:,2])/.008); return out
def points_meta(I,M,X,Nn,Qs):
    """fields computed exactly at each point"""
    M=dict(M); M['tag']=None; M['pad']=padfield(X)*ss((M['wleg']-.5)/.2); ec=Z['eyec']; Xs=X*np.stack([0*X[:,0]+1,np.where(X[:,1]<0,-1.,1.),0*X[:,0]+1],1); o=Xs-ec; r=np.linalg.norm(o,axis=1); o=o/(r[:,None]+1e-9); M['liddeg']=np.stack([np.degrees(np.arctan2(o[:,1],o[:,0])),np.degrees(np.arcsin(np.clip(o[:,2],-1,1)))],1)
    li=np.flatnonzero((TAG=='lidin')&(V[:,1]>0)); d=np.full(len(X),99.); k=r<.045; d[k]=cKDTree(V[li]).query(Xs[k])[0]/MH if k.any() else 0; M['dmar']=d; return M
def raster(size):
    """texel -> face, bilinear coordinates"""
    p=SC+f'raster_{size}.npz'
    U=np.load(D+'uv2b.npz')['U']; import hashlib; h=hashlib.md5(U.tobytes()).hexdigest()
    if os.path.exists(p):
        z=np.load(p)
        if str(z['h'])==h: return z['ix'],z['iy'],z['fi'],z['bu'],z['bv']
    ix=[];iy=[];fi=[];bu=[];bv=[]; P_=np.stack([U[...,0]*size-.5,(1-U[...,1])*size-.5],-1)
    for i,q in enumerate(P_):
        lo=np.floor(q.min(0)-.6).astype(int); hi=np.ceil(q.max(0)+.6).astype(int); xs,ys=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1)); xy=np.stack([xs.ravel(),ys.ravel()],1).astype(float)
        a,b,c,d=q; e=b-a; f=d-a; g=a-b+c-d; w=np.full((len(xy),2),.5)
        for _ in range(5): r=a+e*w[:,:1]+f*w[:,1:]+g*w[:,:1]*w[:,1:]-xy; J1=e+g*w[:,1:]; J2=f+g*w[:,:1]; dt=J1[:,0]*J2[:,1]-J1[:,1]*J2[:,0]; dt=np.where(np.abs(dt)<1e-9,1e-9,dt); w-=np.stack([(r[:,0]*J2[:,1]-r[:,1]*J2[:,0])/dt,(J1[:,0]*r[:,1]-J1[:,1]*r[:,0])/dt],1); w=np.clip(w,-1,2)
        ok=((w>-.02)&(w<1.02)).all(1); ix.append(xy[ok,0]);iy.append(xy[ok,1]);fi.append(np.full(ok.sum(),i));bu.append(w[ok,0]);bv.append(w[ok,1])
    ix,iy,fi=[np.concatenate(a).astype(np.int32) for a in(ix,iy,fi)]; bu,bv=[np.clip(np.concatenate(a),0,1).astype(np.float32) for a in(bu,bv)]; k=(ix>=0)&(iy>=0)&(ix<size)&(iy<size); k_=np.unique(iy[k].astype(np.int64)*size+ix[k],return_index=True)[1]; s=np.flatnonzero(k)[k_]; r=(ix[s],iy[s],fi[s],bu[s],bv[s]); np.savez(p,h=h,ix=r[0],iy=r[1],fi=r[2],bu=r[3],bv=r[4]); return r
def bake(size,name=None):
    U=np.load(D+'uv2b.npz')['U']; ix,iy,fi,bu,bv=raster(size); VM=vertex_meta(); nv=len(ix); out=np.zeros((size,size,4),np.float32); cov=np.zeros((size,size),bool); cov[iy,ix]=True
    # streak noise: white noise smeared along the hair direction in texture space
    dr=comb(); tx=U[:,1]-U[:,0]; ty=U[:,3]-U[:,0]; e1=V[F[:,1]]-V[F[:,0]]; e2=V[F[:,3]]-V[F[:,0]]; d=dr[F].mean(1); a11=(e1*e1).sum(1);a12=(e1*e2).sum(1);a22=(e2*e2).sum(1);b1=(d*e1).sum(1);b2=(d*e2).sum(1);dt=a11*a22-a12**2+1e-18; c1=(b1*a22-b2*a12)/dt; c2=(a11*b2-a12*b1)/dt; dv=tx*c1[:,None]+ty*c2[:,None]; dv/=np.linalg.norm(dv,axis=1,keepdims=True)+1e-12
    dm=np.zeros((size,size,2),np.float32); dm[iy,ix]=(dv*[1,-1])[fi]; wn=np.random.RandomState(1).randn(size,size).astype(np.float32); wn=cv2.GaussianBlur(wn,(0,0),.55); acc=np.zeros((size,size),np.float32); yy,xx=np.mgrid[:size,:size].astype(np.float32); n_=int(round(11*size/4096)); 
    for sgn in(1,-1):
        X_,Y_=xx.copy(),yy.copy()
        for k in range(n_): dx=cv2.remap(dm,X_,Y_,cv2.INTER_NEAREST); X_+=sgn*dx[...,0]*1.2; Y_+=sgn*dx[...,1]*1.2; acc+=cv2.remap(wn,X_,Y_,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    acc/=acc[iy,ix].std(); hr=np.clip(acc[iy,ix]*.6,-1.5,1.5); S_=place(); np.savez(D+'spots2b.npz',S=S_)
    for a in range(0,nv,1500000):
        b=slice(a,a+1500000); I,M=interp_all(VM,fi[b],bu[b],bv[b]); X=I(V); Nn=I(N); Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-9; Qs=Face.toh(I(Z['Vp'][:NS])); M=points_meta(I,M,X,Nn,Qs); c,f_,_=evaluate(X,Nn,Qs,M,hr[b],lownoise(X),S_); out[iy[b],ix[b],:3]=c; out[iy[b],ix[b],3]=f_
    return dilate(out,cov)
def lownoise(X):
    R=rng(9); o=0
    for f_,a in((14,.5),(33,.35),(80,.25)):
        g=R.randn(24,24,24).astype(np.float32); o=o+a*map_coordinates(gaussian_filter(g,.6),(X*f_).T%23,order=1,mode='wrap')*2.2
    return np.clip(o,-1.6,1.6)
def dilate(im,cov,n=12):
    im=im.copy(); c=cov.copy()
    for _ in range(n):
        k=cv2.blur(c.astype(np.float32),(3,3)); s=cv2.blur(im*c[...,None].astype(np.float32),(3,3)); new=(~c)&(k>0); im[new]=s[new]/k[new][:,None]; c|=new
    return im
if __name__=='__main__':
    import time; t=time.time(); size=int(sys.argv[1]) if len(sys.argv)>1 else 2048; os.makedirs(TEX,exist_ok=True); im=bake(size); cv2.imwrite(TEX+f'coat_{size}.png',(im[...,[2,1,0,3]]*255+.5).astype(np.uint8)); print('baked',size,round(time.time()-t,1),'s')
