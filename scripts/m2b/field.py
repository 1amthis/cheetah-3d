"""One fur field for both renderers, per skin vertex (rest pose): comb direction, hair length, coat thickness, relative density, droop; and the skin surface under the coat.
The surface built by m2/build.py is the outside of the fur, so the skin is moved inward by the local coat thickness. Writes data/fur2b.npz."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np
from shape import *; from build import lap,vnormals
import rig; IXJ=rig.IX['jaw']; from scipy.spatial import cKDTree
D=paths.DATA; Z=np.load(D+'mesh2a.npz',allow_pickle=True); NS=int(Z['nskin']); V=Z['V'][:NS]; F=Z['F'][(Z['F']<NS).all(1)]; TAG=Z['tag']; UVP=Z['uv']; La=lap(F,NS); N=vnormals(V,F); px=577-V[:,0]/K; py=565-V[:,2]/K; ya=np.abs(V[:,1]); sg=np.where(V[:,1]<0,-1.,1.); Q=Face.toh(Z["Vp"][:NS]); Q[:,2]=np.abs(Q[:,2]); ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
# ---- guides: (px,py of n618, lateral mm or None, direction (forward, outward, up), hair length mm, coat thickness mm)
BODY_G=[# crest of the neck and shoulders: a rough mane (o270, n116), shorter down the back
 (352,150,0,(-1,0,.10),30,11),(375,166,0,(-1,0,.22),42,17),(405,184,0,(-1,0,.22),48,19),(435,198,0,(-1,0,.16),46,18),(465,207,0,(-1,0,.08),38,14),(500,213,0,(-1,0,.0),26,10),(545,213,0,(-1,0,-.03),20,7.5),(600,204,0,(-1,0,.0),18,6.5),(660,191,0,(-1,0,-.05),18,6.5),(710,188,0,(-1,0,-.12),19,7),(755,198,0,(-1,0,-.45),20,7.5),(785,216,0,(-.75,0,-.85),20,7.5),
 # neck side, throat, chest
 (360,185,60,(-1,0,-.42),24,9),(395,215,75,(-1,0,-.50),22,8.5),(430,225,85,(-1,0,-.45),20,8),(350,225,50,(-.75,.1,-.80),26,10),(372,262,60,(-.65,.1,-.95),24,9.5),(338,238,0,(-.55,0,-1),30,12),(352,280,0,(-.40,0,-1),30,12),(365,315,0,(-.35,0,-1),28,11),(385,340,0,(-.8,0,-.8),26,10),
 # shoulder and upper arm
 (410,245,75,(-.85,0,-.70),17,6.5),(400,285,80,(-.6,0,-.95),15,6),(440,280,90,(-.75,0,-.85),16,6),(425,325,85,(-.45,0,-1),14,5.5),(455,330,75,(-.55,0,-1),20,8),
 # flank and belly: the lower edge hangs as a fringe (o61, n151, n618)
 (480,230,75,(-1,0,-.22),18,6.8),(480,280,90,(-1,0,-.42),18,6.8),(480,325,75,(-1,0,-.65),24,9),(470,354,20,(-.75,-.15,-.8),36,15),(505,355,0,(-.75,0,-.75),36,15),(550,235,85,(-1,0,-.20),17,6.5),(550,285,88,(-1,0,-.38),18,6.8),(550,325,65,(-1,-.05,-.65),26,10),(555,342,0,(-.75,0,-.75),36,15),(620,225,70,(-1,0,-.20),17,6.3),(620,265,70,(-1,0,-.36),18,6.8),(625,298,40,(-.95,-.1,-.65),28,11),(630,304,0,(-.8,0,-.7),34,14),(665,293,0,(-.85,0,-.6),32,13),(655,270,65,(-.95,0,-.50),20,8),
 # thigh: hair turns down and back; longer on the back edge
 (705,215,70,(-1,0,-.40),18,6.5),(690,260,85,(-.8,0,-.80),17,6.3),(740,240,75,(-.85,0,-.85),17,6.3),(700,310,85,(-.45,0,-1),15,5.8),(745,300,85,(-.6,0,-1),17,6.5),(775,280,55,(-.65,0,-1),24,9),(770,320,60,(-.6,0,-1),24,9),(690,350,80,(-.35,0,-1),13,5),(735,350,75,(-.5,0,-1),18,7),(760,340,40,(-.4,0,-1),22,8),(700,340,25,(-.45,-.1,-1),18,7),(720,300,20,(-.5,-.1,-1),22,9)]
LEG_G={'fore':[(430,350,85,(-.45,0,-1),14,5.5),(455,350,65,(-.60,0,-1),22,8.5),(405,360,65,(-.2,0,-1),12,4.6),(432,360,30,(-.4,0,-1),18,7),(452,372,60,(-.5,0,-1),18,6.5),(412,400,60,(-.08,0,-1),9,3.6),(453,400,55,(-.38,0,-1),12,4.4),(417,460,55,(-.05,0,-1),7.5,3.0),(448,460,50,(-.30,0,-1),10,3.8),(418,500,50,(0,0,-1),7,2.8),(448,500,50,(-.30,0,-1),9,3.6),(416,530,50,(.30,0,-1),7.5,3),(441,535,50,(-.25,0,-1),9,3.4),(408,546,50,(.75,0,-.65),8,3.2),(395,552,50,(1,0,-.40),8,3.2),(385,558,50,(1,0,-.55),9,3.2),(430,556,50,(-.3,0,-1),9,3)],
 'hind':[(700,330,95,(-.4,0,-1),15,5.6),(690,350,70,(-.25,0,-1),12,4.6),(745,345,60,(-.55,0,-1),20,7.5),(676,385,65,(-.15,0,-1),10,3.8),(735,385,60,(-.45,0,-1),15,5.5),(695,430,60,(-.10,0,-1),8,3.2),(735,430,55,(-.40,0,-1),11,4.2),(704,470,55,(0,0,-1),7.5,3),(745,470,50,(-.45,0,-1),9,3.4),(702,500,52,(.10,0,-1),7,2.8),(738,500,52,(.10,0,-1),8,3),(690,526,50,(.30,0,-1),7.5,3),(712,535,50,(.25,0,-1),8,3),(665,545,50,(.80,0,-.60),8,3.2),(645,553,50,(1,0,-.45),8,3.2),(700,555,50,(0,0,-1),8,3)]}
# head guides in head px (s behind the nose tip, h up, y lateral): direction (back, up, outward), length mm, thickness mm
HEAD_G=[(12,14,0,(1,.75,0),3.5,1.3),(30,38,0,(1,.95,0),4,1.5),(52,68,0,(.75,1,0),4.2,1.7),(75,98,0,(.75,1,.1),5,2.1),(105,122,0,(1,.75,.12),6.5,2.8),(140,136,0,(1,.55,.15),10,5),(175,145,0,(1,.35,.2),14,7),(215,150,0,(1,.20,.15),16,8.5),(260,150,0,(1,.10,.1),18,9.5),(310,140,0,(1,.08,.1),19,8.5),
 (30,20,25,(1,.55,.35),4,1.5),(60,40,32,(1,.45,.30),4.5,1.6),(90,75,32,(.55,.9,.10),5,1.8),(100,105,45,(.6,.8,.35),7.5,2.9),(135,112,65,(.9,.45,.5),10,5.0),(180,125,75,(1,.10,.45),14,9.5),(230,120,85,(1,-.05,.4),16,9),
 (112,95,56,(.55,.75,.45),6,2.1),(130,92,66,(.9,.4,.3),7,2.4),(150,80,72,(1,.05,.3),7.5,3),(170,72,78,(1,-.12,.35),10,4.3),(205,60,84,(1,-.30,.35),11,5.4),(240,50,90,(1,-.35,.3),15,7.4),
 (92,45,46,(.9,-.55,.5),5,1.8),(115,40,58,(1,-.30,.5),6,2.2),(145,35,72,(1,-.28,.4),9,3.8),(180,20,82,(1,-.42,.35),13,9),(215,0,86,(1,-.55,.3),19,14),(245,-15,86,(1,-.55,.2),20,12.5),(200,-40,74,(.9,-.8,.2),19,13),
 (28,-8,30,(1,-.1,.5),3.5,1.3),(45,5,34,(1,.1,.35),4,1.5),(20,-28,18,(.5,-.80,.5),6,2.2),(24,-40,22,(.25,-1,.25),7,2.4),(38,-34,36,(.8,-.75,.35),7,2.6),(45,-48,38,(.35,-1,.1),8,2.6),(60,-38,46,(.9,-.65,.2),7.5,2.8),(72,-50,46,(.45,-1,.05),9,2.8),(85,-20,54,(1,-.30,.35),7,2.6),(110,-10,60,(1,-.35,.4),9,3.3),(98,-48,53,(.6,-.9,.05),10,3.2),(120,-38,60,(.85,-.75,.15),10,3.8),(150,-30,68,(1,-.60,.3),12,5.2),
 (14,-33,0,(.35,-1,0),4,1.4),(24,-42,14,(.4,-1,.25),7,2.5),(36,-62,0,(.35,-1,0),9,3.6),(45,-58,22,(.7,-1,.2),11,4.2),(60,-78,0,(.8,-1,0),15,6),(90,-72,35,(.9,-.8,.1),15,6),(100,-85,0,(1,-.55,0),20,8),(140,-88,0,(1,-.40,0),22,8.8),(140,-70,45,(1,-.6,.2),18,7),(190,-95,0,(1,-.55,0),26,10.5),(240,-150,0,(.9,-.8,0),28,11),(200,-85,50,(1,-.8,.15),26,10.5)]
# second pass against n618 and n501: the adult coat is short and close, so spots stay crisp; only mane and belly fringe stay long
def _s(g):
    (x,y,z),d,l,t=g[0:3],g[3],g[4],g[5]; belly=(l>=26)&(y>310)&(x>440); crest=(z==0)&(y<216)&(x<520); a,b=(1.45,1.25) if belly else (.45,.52) if crest else (.42,.46) if x<400 else (.62,.56); return (x,y,z,d,l*a,t*b)
BODY_G=[_s(g) for g in BODY_G]; LEG_G={k:[(*g[:4],g[4]*.85,g[5]*.78) for g in v] for k,v in LEG_G.items()}
def _h(g):
    """crown and ruff shorter and closer (they looked spiky in the web version)"""
    s_,h_,y_,d,l,t_=g; k=.68 if (h_>105 and s_>100) else .80 if (s_>=180 and h_<60 and h_>-60) else .72 if (s_<100 and h_<-15 and h_>-50) else 1.; return (s_,h_,y_,d,l*k,t_*(.75 if k<.7 else .9 if k<1 else 1))
HEAD_G=[_h(g) for g in HEAD_G]
def gather(G,ctr,wid,X,yw=1.):
    """Gaussian-weighted mean of guide values at points X (all in the same units)"""
    P=np.array([g[0] for g in G],float); A=np.array([g[1] for g in G],float); d2=((X[:,None,:]-P[None])**2*np.array([1,1,yw])).sum(-1); s2=wid**2; lw=-d2/(2*s2); lw-=lw.max(1,keepdims=True); w=np.exp(lw); return (w@A)/w.sum(1,keepdims=True)
def main():
    out=np.zeros((NS,5))                                # direction (metres frame, left side), length, thickness
    side_y=lambda ya_:np.nan_to_num(ya_)
    def conv(L): return [((a,b,c/(K*1000)),(*np.array(d)/np.linalg.norm(d),l,t)) for a,b,c,d,l,t in L]
    P3=np.stack([px,py,ya/K],1); lg={}
    body=np.isin(TAG,['body','rump']); G=conv(BODY_G); out[body]=gather(G,None,26,P3[body],.6)
    for k in('fore','hind'):
        m=np.isin(TAG,[k,k+'toe','dew'] if k=='fore' else [k,k+'toe']); out[m]=gather(conv(LEG_G[k]),None,13,P3[m],.25)
    tl=TAG=='tail'; u=np.clip(UVP[tl,0],0,1); c=np.array([[796,240],[806,275],[811,300],[812.5,325],[815,344],[820,364],[829,383],[841,399.5],[856,413],[874,424],[894,431.5],[915,435.5],[936,436.5],[955,436],[978,435.5]],float); from scipy.spatial import cKDTree
    q=np.linspace(0,1,400); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; t/=t[-1]; cc=np.stack([np.interp(q,t,c[:,i]) for i in(0,1)],1); tg=np.gradient(cc,axis=0); tg/=np.linalg.norm(tg,axis=1,keepdims=True); i=cKDTree(cc).query(np.stack([px[tl],py[tl]],1))[1]; f=q[i]
    out[tl,0]=-tg[i,0]; out[tl,1]=0; out[tl,2]=-tg[i,1]; out[tl,3]=np.interp(f,[0,.15,.5,.8,.95,1],[14,12.5,14,22,31,36]); out[tl,4]=np.interp(f,[0,.15,.5,.8,.93,1],[5.6,4.7,5.0,7.6,9.5,8])
    hd=np.isin(TAG,['head','nose','lip','lid','lidin','mouth']); hg=[((s_,h_,y_),(-d[0]/np.linalg.norm(d),d[2]/np.linalg.norm(d),d[1]/np.linalg.norm(d),l,t_)) for s_,h_,y_,d,l,t_ in HEAD_G]; out[hd]=gather(hg,None,15,Q[hd])
    # upper lip: the fur of the whisker pads hangs over the mouth line (o207, o46)
    mt=np.flatnonzero(TAG=='mouth'); dm_=np.full(NS,99.); dm_[hd]=cKDTree(V[mt]).query(V[hd])[0]*1000; jw=np.load(D+'weights2a.npz')['W'][:NS][:,IXJ]; s0,h0,y0=Q.T; y0=np.abs(y0); w=(hd&(s0>12)&(s0<118))*np.clip((11-dm_)/4,0,1)*np.clip((.35-jw)/.2,0,1); d_=np.stack([-.80+0*s0,.10*np.clip(y0/20,0,1),-1+0*s0],1); d_/=np.linalg.norm(d_,axis=1,keepdims=True); L_=np.interp(y0,[0,8,22,32,60],[2.2,2.9,3.4,5.0,8.0]); w=w[:,None]; out[:,:3]=out[:,:3]*(1-w)+d_*w; out[:,3:4]=out[:,3:4]*(1-w)+L_[:,None]*w
    # ears: outside from the base to the rim; inside long pale hairs from the front and lower edge cross the opening, short plush elsewhere (n107, n614)
    from earmap import earmap; dr_,an_,bk_,rim_=earmap(V,F,TAG,N,Q); e=TAG=='ear'; out[e,:3]=[-.22,.70,.68]; out[e,3]=np.interp(dr_[e],[0,6,20,45],[5.5,6.5,9,13]); out[e,4]=np.interp(dr_[e],[0,5,20,45],[2.0,2.2,3.0,4.6])
    e=TAG=='earin'; fr=np.clip(np.cos(np.radians(an_[e]+125)),0,1); out[e,0]=-.10; out[e,1]=.30+.62*fr; out[e,2]=.86-.30*fr; out[e,3]=np.interp(dr_[e],[0,4,14,24],[6,11,14,12])*(1+1.05*fr); out[e,4]=np.interp(dr_[e],[0,5,14],[2.6,5.5,7.5])*(1+.55*fr)
    for n,I in zip(('foretoe','hindtoe'),Z['toes']):      # toes: short fur combed forward along each toe and over the gaps, a little longer between them
        m=np.flatnonzero(TAG==n); X=V[m]*[1,1,1]; X=np.c_[X[:,0],np.abs(X[:,1]),X[:,2]]; e=np.stack([np.abs((X-r[:3])@r[6:9]) for r in I],1); i=e.argmin(1); u=((X-I[i,:3])*I[i,3:6]).sum(1)/I[i,9]; gap=np.clip(e.min(1)/.0083,0,1.2)
        lat=np.array([.18,.04,-.04,-.18])[i]; out[m,0]=1.; out[m,1]=lat; out[m,2]=np.interp(u,[-.2,.35,.8,1.1],[-.10,-.18,-.55,-1.0]); out[m,3]=6.2+2.2*ss((gap-.45)/.5); out[m,4]=2.0
    # local caps: lids, lips, nose, pads, claws and dewclaw carry almost no coat thickness
    T=out[:,4]; L=out[:,3]; dl=np.full(NS,99.); mg=np.flatnonzero(TAG=='lidin'); dl[hd]=cKDTree(V[mg]).query(V[hd])[0]*1000; T[:]=np.minimum(T,.25+.16*dl); L[:]=np.minimum(L,1.8+.55*dl)
    lp=np.flatnonzero(TAG=='mouth'); d=np.full(NS,99.); d[hd]=cKDTree(V[lp]).query(V[hd])[0]*1000; y1=np.abs(Q[:,2]); fr_=1-ss((Q[:,0]-60)/40); T[:]=np.minimum(T,np.interp(y1,[14,24],[.5,1.9])*(1-.62*fr_)+np.interp(y1,[14,24],[.45,.30])*(1-.35*fr_)*d); L[:]=np.where(hd,np.minimum(L,1.5+.55*d+30*(1-fr_)),L); 
    bare=np.isin(TAG,['lidin','mouth']); T[bare]=0; L[bare]=0; 
    dr=V*0; dr[:]=out[:,:3]; dr[:,1]*=sg
    # smooth on the surface; directions stay in the tangent plane
    keep=np.isin(TAG,['earin']); 
    for it in range(14):
        dr=.4*dr+.6*(La@dr); 
    for it in range(8): L=.5*L+.5*(La@L); T=.5*T+.5*(La@T)
    th=np.clip((V[:,0]-.28)/.06,0,1); L=L-th*.5*np.maximum(L-17,0)      # throat hair a little shorter, so that it does not hang as a fringe when the neck is stretched level
    n=N.copy()
    for _ in range(3): n=n+La@n; n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    dt=dr-(dr*n).sum(1,keepdims=True)*n; ln=np.linalg.norm(dt,axis=1,keepdims=True)
    for it in range(10):                                # where the guide points straight in or out, take the direction from the neighbours
        dt=dt/(np.linalg.norm(dt,axis=1,keepdims=True)+1e-9); w=np.clip(ln/.35,0,1); s_=La@dt; s_-=(s_*n).sum(1,keepdims=True)*n; dt=dt*w+s_*(1-w)
    dt/=np.linalg.norm(dt,axis=1,keepdims=True)+1e-9; T[bare]=0; L[bare]=0
    # skin = clay moved inward by the coat thickness, kept out of thin parts and smoothed
    mv=T*1e-3; ns=n.copy(); O=-ns*mv[:,None]
    for _ in range(4): O=.5*O+.5*(La@O)
    O[TAG=='earin']*=.22; O[bare]=0; mir=Z['mir']; O=.5*(O+O[mir]*[1,-1,1])
    np.savez(D+'fur2b.npz',dir=dt.astype(np.float32),len=L.astype(np.float32),thick=T.astype(np.float32),off=O.astype(np.float32)); print('length mm',np.percentile(L[~bare],(2,25,50,75,98)).round(1),'thickness mm',np.percentile(T[~bare],(2,25,50,75,98)).round(1)); return dt,L,T,O
if __name__=='__main__': main()
