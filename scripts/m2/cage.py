"""All-quad control cage, left half built by hand-designed topology then mirrored.
Head-neck-trunk is one tube (rings u, 16 quads per half ring). Holes in the tube carry concentric loops: eye 16, ear 14, legs 20, tail 12.
Leg tube of 20 ends in a 8x2 toe panel: four toes of 8 + dewclaw (fore). Lips are a slit along a tube line, so loops run round the mouth; the mouth is a closed bag to the throat."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np
from shape import *
S=Surf(); M=16; JM=11
RU=[0,1,2,3,4,5,6,7,8,8.7,9.4,10.1,10.8,11.6,12.4,13.2,14,14.65,15.3,15.95,16.7,17.5,18.3,19.2,20.1,21.0,21.55]+list(22.1+np.array([0,.4,.8,1.2,1.55,1.9,2.3]))+list(24.4+.7083*np.arange(1,12))+list(32.9+.8*np.arange(7))+[38.3,38.8,39.4,40]
IF=RU.index(22.1); IH=[i for i,u in enumerate(RU) if abs(u-32.9)<1e-6][0]; IE=8; IA=RU.index(14); NR=len(RU)
class Cage:
    def __init__(s): s.p=[]; s.uv=[]; s.tag=[]; s.mid=[]; s.f=[]; s.ft=[]; s.lid={}; s.jaw={}; s.earw={}; s.toe={}; s.leather=set()
    def v(s,p,tag,uv=(-1,-1),mid=False): s.p.append(np.array(p,float)); s.uv.append(uv); s.tag.append(tag); s.mid.append(mid); return len(s.p)-1
    def q(s,a,b,c,d,t='skin'): s.f.append((a,b,c,d)); s.ft.append(t)
def theta(u):
    """ring angles; vertex JM follows the mouth line in front, relaxing to even spacing behind the corner"""
    tm=np.interp(u,[0,1,2,3,4,5,6,7,8,9.5,11.5,13],[.69,.706,.728,.746,.760,.770,.775,.775,.772,.766,.72,(1-np.cos(np.pi*11/16))/2]); a=np.arccos(1-2*tm); j=np.arange(M+1.); return np.where(j<=JM,a*j/JM,a+(np.pi-a)*(j-JM)/(M-JM))
def eye():
    """eyeball centre, radius, and the lid aperture as directions (deg lateral, deg up) going round; the outer corner sits higher"""
    c=hp(*EYE['c']); R=EYE['R']*MH*HS; ap=np.array([(-30,3),(-26,11),(-19,17),(-9,20.5),(6,22.5),(24,24),(43,24.5),(62,23),(84,17.5),(73,8),(61,-1),(47,-9),(32,-15.5),(15,-20),(1,-21),(-11,-18.5),(-22,-11)],float); return c,R,ap      # outer corner level with the middle of the eyeball, seen from the side in o11 (s 127)
def dirs(a,b): a,b=np.radians(a),np.radians(b); return np.stack([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)],-1)
def periodic(ap,ctr,ang):
    q=np.arctan2(ap[:,1]-ctr[1],ap[:,0]-ctr[0]); o=np.argsort(q); q=q[o]; A=ap[o]; q3=np.r_[q-2*np.pi,q,q+2*np.pi]; A3=np.r_[A,A,A]; return PchipInterpolator(q3,A3,axis=0)(ang)
def build(eyeopen=1.0,face=None):
    face=face or Face(); C=Cage(); g=np.full((NR,M+1),-1); hole=lambda i,j:(IE<i<IE+4 and 3<j<7) or (IA<i<IA+3 and 2<j<6) or (IF<i<IF+6 and 10<j<14) or (IH<i<IH+6 and 9<j<13)
    for i,u in enumerate(RU):
        X=S(np.full(M+1,u),theta(u)); wf=np.clip((u-.2)/1.6,0,1)*np.clip((17.4-u)/2,0,1); X=X*(1-wf)+face.project(X)*wf if wf>0 else X
        for j in range(M+1):
            if hole(i,j): continue
            th=theta(u)[j]; p=X[j].copy(); p[1]=0 if j in(0,M) else p[1]; g[i,j]=C.v(p,'head' if u<=16.5 else 'body',(u,th),j in(0,M))
    for i,dj in((0,{3:5,4:8,5:9.5,6:9,7:6,8:3,9:1}),(1,{4:2,5:3.5,6:3.5,7:2})):             # the nose is rounded in plan: nostrils open to the side (o46, o270)
        for j,ds in dj.items(): C.p[g[i,j]]=C.p[g[i,j]]-np.array([ds*MH*HS,0,0])
    up=g.copy(); lo=g.copy()                       # lip slit: duplicate row JM for rings 0..7
    for i in range(8): lo[i,JM]=C.v(C.p[g[i,JM]]+np.array([.0004,-.0010,.0046])*np.clip((8-i)/4,0,1),'lip',C.uv[g[i,JM]]); C.tag[g[i,JM]]='lip'
    def inhole(i,j): return (IE<=i<IE+4 and 3<=j<7) or (IA<=i<IA+3 and 2<=j<6) or (IF<=i<IF+6 and 10<=j<14) or (IH<=i<IH+6 and 9<=j<13)
    for i in range(NR-1):
        for j in range(M):
            if inhole(i,j): continue
            G=up if j<JM else lo; C.q(G[i,j],G[i,j+1],G[i+1,j+1],G[i+1,j])
    # ---- nose / lip / chin cap: rows r 0..10 (top to bottom), cols c 0..3
    capx={0:(637,252),1:(641,254),2:(642.5,260),3:(641,268),4:(637,280),5:(629.5,286),6:(629,289),7:(627,294),8:(618.5,300),9:(609.5,312),10:(598,329)}
    capy={6:(1.5,4),7:(3,6),8:(3,6),9:(1.5,3.5)}
    capw={1:(8,15),2:(9,17),3:(9,18),4:(7.5,16.5),5:(4.5,16),6:(9,22),7:(12,26),8:(12.5,25),9:(9,18.5)}
    capd={1:(.7,4.5),2:(.9,6),3:(1.5,8),4:(1.5,8),5:(0,4),6:(-1,4),7:(0,5),8:(1,6),9:(2,7)}
    cu=np.full((11,4),-1); cl=cu.copy()
    for r in range(11):
        for c in range(4):
            if c==3: cu[r,c]=up[0,3+r]; cl[r,c]=lo[0,3+r]; continue
            if r==0: cu[r,c]=cl[r,c]=up[0,c]; continue
            if r==10: cu[r,c]=cl[r,c]=lo[0,16-c]; continue
            x,y=capx[r]; w=0 if c==0 else capw[r][c-1]; d=0 if c==0 else capd[r][c-1]; y+=0 if c==0 or r not in capy else capy[r][c-1]; cu[r,c]=cl[r,c]=C.v(hp(640-(x-d),262-y,w),'nose',(-1,-1),c==0)
            if r==8: cl[r,c]=C.v(hp(640-(x-d)+1.2+.8*(c==2),262-y+(2.6,3.6,6.)[c],w*.86),'nose',(-1,-1),c==0)
    for r in range(10):
        G=cu if r<8 else cl
        for c in range(3):
            if r==3 and c in(1,2): continue                                # nostril
            C.q(G[r,c],G[r+1,c],G[r+1,c+1],G[r,c+1],'skin')
    # nostril: comma-shaped opening traced on o207/n614 (lateral, height), then a pocket running back and in
    bd=[cu[3,1],cu[4,1],cu[4,2],cu[4,3],cu[3,3],cu[3,2]]; tg=np.array([(9.5,-9.5),(10,-13),(15,-14.6),(21.5,-10.8),(27,-2.5),(17.5,-8.8)],float); Qb=Face.toh(np.array([C.p[k] for k in bd])); cn=Qb.mean(0); prev=bd
    from scipy.interpolate import RBFInterpolator
    dep=RBFInterpolator(np.c_[Qb[:,2],Qb[:,1]],Qb[:,0],kernel='thin_plate_spline',smoothing=1.); s0=dep(tg); tc=tg.mean(0)
    for ds,sc,off in((-1.2,1.12,0),(1.0,.92,0),(7,.74,-.5),(16,.55,-1.5)):
        q=tc+(tg-tc)*sc; cur=[C.v(Face.tom(np.array([s0[k]*(1 if ds<5 else 0)+(s0.mean() if ds>=5 else 0)+ds,q[k,1]+(1 if ds>5 else 0)*2,q[k,0]+off])),'nose',(-1,-1)) for k in range(6)]
        for k in range(6): C.q(prev[k],prev[(k+1)%6],cur[(k+1)%6],cur[k],'skin')
        prev=cur
        C.leather.update(cur)
    C.leather.update(int(cu[r,c]) for r in range(6) for c in range(4) if (r<5 and not(r==4 and c==3)) or (r==5 and c<2))
    C.q(prev[0],prev[1],prev[2],prev[5],'skin'); C.q(prev[5],prev[2],prev[3],prev[4],'skin')
    # ---- mouth bag
    U=[g[8,JM]]+[up[i,JM] for i in range(7,-1,-1)]+[cu[8,2],cu[8,1],cu[8,0]]; Lw=[g[8,JM]]+[lo[i,JM] for i in range(7,-1,-1)]+[cl[8,2],cl[8,1],cl[8,0]]; n=len(U); th0=hp(168,-34,0); C.lipU=U; C.lipL=Lw
    def bag(path,sg):
        prev=path; rows=[]
        for d in range(1,8):
            cur=[]
            for k,vi in enumerate(path):
                p=C.p[vi]; mid=k==n-1; f=k/(n-1); e=min(1,k/2)                # e: taper towards the corner
                if d<=2: inn=(.0028,.0050)[d-1]; q=p+np.array([-inn*(f**2)*1.4,-min(inn,p[1]*.8)*(1 if not mid else 0),sg*(-.0002,.0075)[d-1]*e])
                else:
                    t=(d-2)/5; a=k/(n-1)*np.pi/2; thr=th0+np.array([0,.013*np.cos(a),sg*.010*np.sin(a)]); q=p+np.array([-.0075*f**2,-min(.007,p[1]*.8),sg*(.0105 if sg>0 else .012)*e]); q=q*(1-t)+thr*t; q[2]+=sg*.006*np.sin(np.pi*t)*f
                if mid: q[1]=0
                cur.append(C.v(q,'mouth',(-1,-1),mid))
            if d==1: cur[0]=cur[0]
            for k in range(n-1): C.q(prev[k],prev[k+1],cur[k+1],cur[k],'skin' if d==1 and sg>0 or (d<=2 and k<4) else 'lips' if d<=3 else 'mouth')
            for k,vi in enumerate(cur): C.jaw[vi]=np.interp(k,[0,1,2,3],[.5,.22,.07,0.] if sg>0 else [.5,.78,.93,1.])
            prev=cur
        return prev
    # corner column is shared by both lips on every loop
    a=bag(U,1); nU=len(C.p); b=bag(Lw,-1)
    # merge lower corner column into the upper one
    rep={}; m=7*n
    for d in range(7): rep[nU+d*n]=nU-m+d*n
    C.f=[tuple(rep.get(x,x) for x in q) for q in C.f]; b[0]=a[0]
    for k,(x_,y_) in enumerate(zip(U,Lw)): C.jaw[x_]=np.interp(k,[0,1,2,3],[.5,.22,.07,0.]); C.jaw[y_]=np.interp(k,[0,1,2,3],[.5,.78,.93,1.])
    for d in range(7): C.jaw[nU-m+d*n]=.5
    mm=[None]+[C.v((C.p[a[k]]+C.p[b[k]])/2-np.array([.004,0,0]),'mouth',(-1,-1),k==n-1) for k in range(1,n)]
    C.jaw.update({x_:.5 for x_ in mm[1:]})
    C.q(a[0],a[1],mm[1],b[1],'mouth')
    for k in range(1,n-1): C.q(a[k],a[k+1],mm[k+1],mm[k],'mouth'); C.q(mm[k],mm[k+1],b[k+1],b[k],'mouth')
    def loop(i0,ni,j0,nj):
        """hole boundary, starting mid-front edge, going dorsal/outer, back, ventral, front"""
        L=[g[i0,j] for j in range(j0+nj//2,j0-1,-1)]+[g[i,j0] for i in range(i0+1,i0+ni+1)]+[g[i0+ni,j] for j in range(j0+1,j0+nj+1)]+[g[i,j0+nj] for i in range(i0+ni-1,i0-1,-1)]+[g[i0,j] for j in range(j0+nj-1,j0+nj//2,-1)]; return L
    def rings(L,R,t='skin'):
        n=len(L); prev=L
        for cur in R:
            for k in range(n): C.q(prev[k],cur[k],cur[(k+1)%n],prev[(k+1)%n],t)
            prev=cur
        return prev
    # ---- eye
    ec,ER,ap=eye(); L=loop(IE,4,3,4); ctr=np.array([20.,4.]); SC=[1.01,1.02]; BP=np.array([C.p[k] for k in L]); D=BP-ec; D/=np.linalg.norm(D,axis=1,keepdims=True); al=np.degrees(np.arctan2(D[:,1],D[:,0])); be=np.degrees(np.arcsin(D[:,2])); ang=np.unwrap(np.arctan2(be-ctr[1],al-ctr[0]))
    even=ang[0]-np.arange(16)*2*np.pi/16*np.sign(ang[0]-ang[-1]); ang=.45*ang+.55*(even+np.mean(ang-even)); A=periodic(ap,ctr,(ang+np.pi)%(2*np.pi)-np.pi); A=ctr+(A-ctr)*[SC[0],SC[1]*eyeopen]
    margin=ec+dirs(A[:,0],A[:,1])*(ER+.0016); R=[]; C.eye=(ec,ER)
    for t in(.36,.66,.87):
        X=BP*(1-t)+margin*t; Y=face.project(X); X=X*t**2+Y*(1-t**2); r=np.linalg.norm(X-ec,axis=1); X=ec+(X-ec)/r[:,None]*np.maximum(r,ER+.0026)[:,None]; R.append([C.v(x,'lid') for x in X])
    R.append([C.v(x,'lid') for x in margin]); R.append([C.v(x,'lidin') for x in ec+dirs(ctr[0]+(A[:,0]-ctr[0])*.99,ctr[1]+(A[:,1]-ctr[1])*.98)*(ER+.0001)]); A2=ctr+(A-ctr)*1.25; R.append([C.v(x,'lidin') for x in ec+dirs(A2[:,0],A2[:,1])*(ER+.0004)]); rings(L,R); C.margin=R[3]
    # lids turn about the line through the two canthi; each rim point gets the share of the turn that brings upper and lower rims together
    ca,cb=dirs(*(ctr+(ap[0]-ctr)*SC).reshape(2,1))[0],dirs(*(ctr+(ap[8]-ctr)*SC).reshape(2,1))[0]; hx=(cb-ca)/np.linalg.norm(cb-ca); u0=ca+cb; u0-=hx*(u0@hx); u0/=np.linalg.norm(u0); w0=np.cross(u0,hx); w0*=np.sign(w0[2])
    lt=lambda D_:(np.degrees(np.arccos(np.clip(D_@hx,-1,1))),np.degrees(np.arctan2(D_@w0,D_@u0))); fa=np.linspace(-np.pi,np.pi,721); fine=ctr+(periodic(ap,ctr,fa)-ctr)*[SC[0],SC[1]*eyeopen]; ft,fp=lt(dirs(fine[:,0],fine[:,1])); U_,D_=fp>=0,fp<0; cu=lambda t,M_:np.interp(t,ft[M_][np.argsort(ft[M_])],fp[M_][np.argsort(ft[M_])])
    mt,mp=lt(dirs(A[:,0],A[:,1])); op=cu(mt,U_)-cu(mt,D_); cl=cu(mt,D_)+.24*op; tu=np.where(mp>=0,(mp-cl)+.05*op,0); td=np.where(mp<0,(cl-mp)+.05*op,0); C.lidang=(float(tu.max()),float(td.max())); C.lidax=hx; up_=np.where(mp>=0,tu/tu.max(),-td/td.max()); print('lid turn, deg',np.round(C.lidang,1))
    for ri,rw_ in zip(R,(.10,.42,.82,1,1,1)):
        for k,vi in enumerate(ri): C.lid[vi]=float(rw_*up_[k])
    # ---- ear
    L=loop(IA,3,2,4); BP=np.array([C.p[k] for k in L]); c0=BP.mean(0); d=np.array([-.10,.75,.66]); d/=np.linalg.norm(d); nrm=np.array([1,.45,.05]); nrm=nrm-d*(nrm@d); nrm/=np.linalg.norm(nrm); w=np.cross(nrm,d); w*=np.sign(w[2]); E=.0585*HS; hw=.0275*HS; R=[]
    q=BP-c0; f=q@nrm; l=q@w; a=np.degrees(np.arctan2(f/np.abs(f).max(),l/np.abs(l).max()))   # 0 upper-inner edge, +90 front, -90 back
    ka=[-180,-150,-120,-90,-60,-30,0,30,60,90,120,150,180]; kw=[-1.0,-.84,-.46,0,.44,.80,.97,.74,.40,0,-.45,-.84,-1.0]; kz=[.24,.60,.92,1.0,.92,.58,.22,.10,.05,.03,.05,.10,.24]; kn=[.004,.001,-.002,-.003,-.002,.001,.004,.010,.013,.014,.013,.010,.004]
    er=np.array([(-188,284,57,110),(-162,291,80,130),(-142,297,103,142),(-118,299,131,142),(-95,296,146,131),(-75,289,153,113),(-38,276,150,91),(1,264,133,72),(27,257,115,63),(42,255,102,63),(63,254,90,69),(89,255,77,78),(110,258,67,87),(133,267,59,97),(172,284,57,110),(198,291,80,130)],float)      # rim traced on n403, n614 and n107 (y,h) and o270 (s)
    rim=Face.tom(PchipInterpolator(er[:,0],er[:,1:])(a)); back=np.clip(-np.sin(np.radians(a)),0,1); side=np.cos(np.radians(a))
    C.earw.update({int(i):.55 for i in L})
    # outer shell: each spoke is a cubic curve that leaves the skull upward and reaches the rim from behind, so the cup is round edge-on as well as face-on
    up_=Face.tom(np.array([[0,1.,.55]]))[0]-Face.tom(np.array([[0,0,0.]]))[0]; up_/=np.linalg.norm(up_); bk=np.array([-1,-.10,-.10]); bk/=np.linalg.norm(bk); H_=np.linalg.norm(rim-BP,axis=1)[:,None]; bz=back[:,None]**.7
    lat=np.clip(-side,0,1)[:,None]**.7; P1=BP+(rim-BP)*(np.array([[.33,.33,.33]])*(1-lat)+np.array([[.30,.74,.30]])*lat)*(1-bz)+bz*(up_*H_*.36+bk*.004)     # the outer edge leaves the cheek at full width (n107, n614)
    P2=BP*(1-.72)+rim*.72; P2=P2*(1-bz)+bz*(rim+bk*.0175*HS+up_*-.004+w*(.004*side)[:,None])
    def shell(t): return BP*(1-t)**3+3*P1*t*(1-t)**2+3*P2*t*t*(1-t)+rim*t**3
    for t in(.20,.42,.66,.88): R.append([C.v(x,'ear') for x in shell(t)]); C.earw.update({i:min(1,t*.6+.80) for i in R[-1]})
    R.append([C.v(x,'ear') for x in rim])
    C.earw.update({i:1. for i in R[-1]})
    # inner wall: the outer shell moved towards the ear's own axis by the thickness of the ear (3 mm at the rim, 5 mm at the base)
    axis=lambda t:(shell(t)*(.35+back[:,None])).sum(0)/(.35+back).sum()
    def inner(t,th,fw): q_=shell(t); d_=axis(t)-q_; d_/=np.linalg.norm(d_,axis=1,keepdims=True)+1e-9; return q_+d_*th*HS-bk*(fw*back)[:,None]
    for t,th,fw in((.95,.0036,.0003),(.78,.0058,.0030),(.50,.0075,.0045),(.26,.0100,.0035)): X=inner(t,th,fw); R.append([C.v(x,'earin') for x in X]); C.earw.update({i:min(1,t*.4+.80) for i in R[-1]})
    last=rings(L,R)
    # close the canal: loop of 14 = 3 x 4 grid, corners follow the hole layout
    X=np.array([C.p[k] for k in last]); G=np.full((4,5),-1); pos={}
    order=[(0,2),(0,1),(0,0),(1,0),(2,0),(3,0),(3,1),(3,2),(3,3),(3,4),(2,4),(1,4),(0,4),(0,3)]
    for k,(i,j) in enumerate(order): G[i,j]=last[k]
    for i in(1,2):
        for j in(1,2,3): x=.5*((1-i/3)*C.p[G[0,j]]+i/3*C.p[G[3,j]])+.5*((1-j/4)*C.p[G[i,0]]+j/4*C.p[G[i,4]]); G[i,j]=C.v(x-d*.003,'earin'); C.earw[int(G[i,j])]=.85
    for i in range(3):
        for j in range(4): C.q(G[i,j],G[i,j+1],G[i+1,j+1],G[i+1,j])
    C.ear=(c0,d,w,nrm)
    # ---- legs
    psi=np.arange(20)*np.pi/10; cf,sf=np.cos(psi),np.sin(psi)
    def ring(fr,re,y,b,tilt,tag,sq=1.0):
        F_,R_=P(*fr),P(*re); c=(F_+R_)/2; e=(F_-R_)/2; X=np.zeros((20,3)); X[:,0]=c[0]+e[0]*cf; X[:,2]=c[1]+e[1]*cf+tilt*sf; X[:,1]=y+b*sf; return [C.v(x,tag) for x in X]
    FORE=[((404,350),(455,349),.066,.036,.026),((406,365),(455,363),.067,.033,.012),((409,379),(455,378),.065,.0315,.004),((411,393),(454.5,392),.063,.031,0),((413,408),(454,407),.060,.028,0),((414.5,424),(452,423),.0585,.026,0),((416,441),(450,440),.057,.0235,0),((417,457),(448,456),.0555,.0215,0),((418,471),(447,470),.054,.020,0),((418,483),(446,482),.0525,.0205,0),((418,493),(446,492),.0515,.0225,0),((418,502),(448,501),.051,.0245,0),((417.5,511),(449,511),.050,.0243,0),((417,521),(446,521),.0495,.0248,0),((416,532),(441,532),.049,.0268,0),((412.5,541),(441,545),.0485,.0298,0),((408,546.5),(438,557),.0485,.0325,0)]
    HIND=[((667,303),(774,302),.058,.047,.010),((667,325),(761,325),.064,.045,0),((667,345),(749,343),.067,.041,0),((669,364),(741,360),.067,.036,0),((674,383),(737,376),.066,.032,0),((681,402),(734,392),.064,.028,0),((689,420),(733,408),.062,.024,0),((696,436),(734,424),.060,.021,0),((700,450),(736,439),.057,.019,0),((703,462),(739,454),.055,.019,0),((704,473),(745,466),.054,.021,0),((704,484),(747.5,476),.053,.0215,0),((703.5,494),(744,488),.0525,.0195,0),((701,504),(737,498),.052,.0178,0),((696,515),(728,512),.051,.0172,0),((689,526),(718,526),.050,.0205,0),((679,536),(709,539),.049,.0248,0),((667,542),(704,551),.0485,.029,0)]
    def leg(L,RG,nm,top,bot,yc,wid,ztop,toe,sc,skipdew=None):
        R=[ring(*r,nm) for r in RG]; prev=L
        for ri,cur in enumerate(R):
            for k in range(20):
                if skipdew and ri-1 in skipdew[0] and k in skipdew[1]: continue
                C.q(prev[k],cur[k],cur[(k+1)%20],prev[(k+1)%20])
            prev=cur
        tx,_=P(*top); bx,_=P(*bot); m=np.arange(-4,5)/4; arc=lambda m:-.013*m**2-.002*m; e=[None]*20
        for im,mm_ in enumerate(m): k=(im-4)%20; e[k]=C.v((tx+arc(mm_)+(.0015 if im%2 else -.003),yc+wid*mm_,ztop-.0055*mm_**2+(.0042 if im%2 else -.0036)),nm); k2=(10-(im-4))%20; e[k2]=C.v((bx+arc(mm_),yc+wid*.96*mm_,.0050),nm)
        for k,s_ in((5,1),(15,-1)): e[k]=C.v(((tx+bx)/2+arc(1),yc+s_*wid*1.06,ztop*.50),nm)
        for im in range(9): k=(im-4)%20; C.p[prev[k]]=C.p[prev[k]]+np.array([0,0,.0018 if im%2 else -.0014])
        for k in range(20): C.q(prev[k],e[k],e[(k+1)%20],prev[(k+1)%20])
        web=[e[15]]+[C.v((np.array(C.p[e[t%20]])*.5+np.array(C.p[e[10-t]])*.5)+[.004,0,0],nm) for t in(-2,0,2)]+[e[5]]; info=[]
        for q in range(4):
            a=-4+2*q; L8=[e[a%20],e[(a+1)%20],e[(a+2)%20],web[q+1],e[(10-(a+2))%20],e[(10-(a+1))%20],e[(10-a)%20],web[q]]; base=np.mean([C.p[k] for k in L8],0); ln=toe[q]; ax=np.radians((-5,-1.5,1.5,5)[q]); fw=np.array([np.cos(ax),np.sin(ax),0]); lt=np.array([-np.sin(ax),np.cos(ax),0]); hw=wid*.262; y0=base+[(-.0012,0,0,-.0012)[q],(.0034,.0004,-.0004,-.0034)[q],-base[2]]; R8=[]
            for dd,zt,zb,h_ in((.14,.0400,.0058,1.02),(.34,.0438,.0032,1.12),(.56,.0412,.0004,1.17),(.78,.0300,.0002,1.08),(.94,.0185,.0034,.84)):
                zt=zt*sc; c=y0+fw*(ln*dd+.004); zm=(zt+zb)/2; hh=(zt-zb)/2; sh=[(-.70,.88),(0,1.06),(.70,.88),(1,.0),(.72,-1),(0,-1),(-.72,-1),(-1,.0)]; slope=np.array([-.10,0,.05])*0
                R8.append([C.v(c+lt*(a_*hw*h_)+[0,0,zm+hh*b_],nm+'toe') for a_,b_ in sh])
            last=rings(L8,R8); X=np.array([C.p[k] for k in last]).mean(0); cv=C.v(X+fw*ln*.07,nm+'toe')
            for k in(1,3,5,7): C.q(last[k-1],last[k],last[(k+1)%8],cv)
            info.append((y0,fw,lt,ln,hw,sc)); C.toe.update({x_:(q,w_) for ri_,w_ in zip(R8,(.45,.85,1,1,1)) for x_ in ri_}); C.toe[cv]=(q,1.)
        return R,info
    LF=loop(IF,6,10,4); R,C.ftoe=leg(LF,FORE,'fore',(403,549),(414,564),.0485,.0325,.0335,(.0240,.0366,.0352,.0248),1.0,(range(11,13),(16,17)))
    LH=loop(IH,6,9,4); RH,C.htoe=leg(LH,HIND,'hind',(655,545),(668,563),.0485,.0300,.0325,(.0246,.0376,.0362,.0254),.97)
    # ---- dewclaw: 2x2 patch on the inner-front of the wrist
    a,b,c_=R[11],R[12],R[13]; L8=[a[17],a[16],b[16],c_[16],c_[17],c_[18],b[18],a[18]]; L8=[a[16],b[16],c_[16],c_[17],c_[18],b[18],a[18],a[17]]; cm=C.p[b[17]]; BP=np.array([C.p[k] for k in L8]); od=np.array([.25,-.93,-.1]); od/=np.linalg.norm(od); down=np.array([.45,-.15,-.88]); R8=[]
    for t,rad,ofs in((.25,.86,(.0016,.0005)),(.55,.70,(.0036,.0030)),(.85,.50,(.0044,.0070)),(1.0,.30,(.0030,.0105))): R8.append([C.v(x,'dew') for x in cm+(BP-BP.mean(0))*rad*[1,.9,.8]+od*ofs[0]+down*ofs[1]])
    C.f=[q for q in C.f if b[17] not in q]; C.ft=C.ft[:len(C.f)]
    last=rings(L8,R8); cv=C.v(np.mean([C.p[k] for k in last],0)+down*.0015,'dew')
    for k in(0,2,4,6): C.q(last[(k-1)%8],last[k],last[k+1],cv)
    C.dew=(cm+od*.0032+down*.0075,down+od*.10)
    # ---- rump panel and tail
    e=NR-1; m1=[None]*11; m0=[None]*11; at=lambda px,py,y:np.array([*P(px,py)[:1],y,P(px,py)[1]]); i0=IH+6
    # last trunk ring: j0-4 wrap the tail root, j4-14 run down beside the midline under the tail
    Et=[at(800,231,0),at(800,238,.017),at(800,252,.028),at(799,267,.029),at(798,280,.021)]+[at(797-29*f**1.2,280+18*f,.021-.005*f) for f in np.linspace(.1,1,10)]+[at(766,299,.008),at(765,299.5,0)]
    for j,q_ in zip(range(9,14),((764,258,.078),(774,264,.073),(784,271,.063),(790,279,.048),(787,288,.030))): C.p[g[i0,j]]=at(*q_)
    C.p[g[i0,14]]=at(774,292,.018)
    R0=[C.p[g[i0,j]].copy() if g[i0,j]>=0 else None for j in range(M+1)]
    for i in range(i0+1,NR):
        t=(i-i0)/(e-i0)
        for j in range(M+1): C.p[g[i,j]]=R0[j]*(1-t)+Et[j]*t; C.tag[g[i,j]]='rump'
    TL=[(797,250),(803,262),(808,280),(810.5,300),(812,322),(814.5,344),(820,364),(829,383),(841,399.5),(856,413),(874,424),(894,431.5),(915,435.5),(936,436.5),(955,436),(970,435.5)]; TA=[20,16.5,14.0,13.0,12.6,12.3,12.0,12.0,12.0,12.0,12.0,12.4,13.2,13.8,13.2,9.5]
    for r in range(11):
        f=r/10; m0[r]=C.v(at(796.5-29*f**1.2,287+12.5*f,0),'rump',(-1,-1),True) if r<10 else g[e,16]; m1[r]=C.v(at(797-29*f**1.2,284+15*f,.010-.002*f),'rump') if r<10 else g[e,15]
    G=[[m0[r],m1[r],g[e,4+r]] for r in range(11)]
    for r in range(10):
        for c in range(2): C.q(G[r][c],G[r][c+1],G[r+1][c+1],G[r+1][c],'skin')
    half=[g[e,0],g[e,1],g[e,2],g[e,3],g[e,4],m1[0],m0[0]]; tl=np.array(TL,float); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(tl,axis=0),axis=1))]; cs=CubicSpline(t,tl); ca=PchipInterpolator(t,TA); prev=half; nT=30; q0=(t[2]+t[3])/2
    def tring(q):
        c=cs(q); dv=cs(q,1); dv/=np.linalg.norm(dv); nv=np.array([dv[1],-dv[0]]); rad=float(ca(q)); L_=[]
        for k in range(7): a=np.pi*k/6; pxy=c+nv*np.cos(a)*rad; X=P(*pxy); L_.append(np.array([X[0],0 if k in(0,6) else rad*K*.95*np.sin(a),X[1]]))
        return L_
    def addring(L_,u):
        nonlocal prev
        cur=[C.v(L_[k],'tail',(u,np.pi*k/6),k in(0,6)) for k in range(7)]
        for k in range(6): C.q(prev[k],prev[k+1],cur[k+1],cur[k])
        prev=cur
    A0=[C.p[k].copy() for k in half]; B0=tring(q0)
    for f in(.27,.52,.77): addring([a*(1-f)+b*f+np.array([-.010*np.sin(np.pi*f)*np.cos(np.pi*k/12)**2,0,.004*np.sin(np.pi*f)*np.cos(np.pi*k/12)**2]) for k,(a,b) in enumerate(zip(A0,B0))],q0/t[-1]*f)
    for r in range(nT+1): q=q0+(t[-1]-q0)*(r/nT)**.98; addring(tring(q),q/t[-1])
    X=P(978,435.5); cc=C.v((X[0],0,X[1]),'tail',(1,0),True); y1=[C.p[prev[k]] for k in range(7)]; mid=[C.v((X[0]+.004,.010,X[1]),'tail',(1,1.5))]
    C.q(prev[0],prev[1],prev[2],cc) if False else None
    # half cap 2x3: columns prev0-1-2 / centre / prev4-5-6 with prev3 at the side
    s1=mid[0]; C.q(prev[0],prev[1],s1,cc); C.q(prev[1],prev[2],prev[3],s1); C.q(s1,prev[3],prev[4],prev[5]); C.q(cc,s1,prev[5],prev[6])
    C.tail=(cs,t[-1]); C.g=g; return C
def finish(C):
    """drop orphans, mirror, orient consistently. returns V,F,tag,uv,mirror map,face tag"""
    V=np.array(C.p); F=np.array(C.f); mid=np.array(C.mid); used=np.zeros(len(V),bool); used[F.ravel()]=True; new=np.cumsum(used)-1; V=V[used]; F=new[F]; mid=mid[used]; tag=np.array(C.tag)[used]; uv=np.array(C.uv,float)[used]; V[mid,1]=0
    n=len(V); mm=np.arange(n); mm[~mid]=n+np.arange((~mid).sum()); Vm=V[~mid]*[1,-1,1]; F2=mm[F][:,::-1]; mir=np.r_[mm,np.flatnonzero(~mid)]; VV=np.r_[V,Vm]; FF=np.r_[F,F2]; side=np.r_[np.where(mid,0,1),-np.ones((~mid).sum(),int)]
    # consistent winding by flood fill
    from collections import defaultdict,deque
    E=defaultdict(list)
    for fi,f in enumerate(FF):
        for a,b in zip(f,np.roll(f,-1)): E[(min(a,b),max(a,b))].append((fi,a<b))
    bad=[e for e,l in E.items() if len(l)!=2]; flip=np.full(len(FF),-1); 
    for s0 in range(len(FF)):
        if flip[s0]>=0: continue
        flip[s0]=0; Q=deque([s0])
        while Q:
            fi=Q.popleft(); f=FF[fi]
            for a,b in zip(f,np.roll(f,-1)):
                for fj,d in E[(min(a,b),max(a,b))]:
                    if fj==fi: continue
                    same=d==(a<b); v=flip[fi]^(1 if same else 0)
                    if flip[fj]<0: flip[fj]=v; Q.append(fj)
    FF[flip==1]=FF[flip==1][:,::-1]; T=np.r_[FF[:,[0,1,2]],FF[:,[0,2,3]]]; vol=np.einsum('ij,ij->i',VV[T[:,0]],np.cross(VV[T[:,1]],VV[T[:,2]])).sum()/6
    if vol<0: FF=FF[:,::-1]
    ft=np.array(C.ft); return VV,FF,np.r_[tag,tag[~mid]],np.r_[uv,uv[~mid]],mir,np.r_[ft,ft],side,new,bad,vol
if __name__=='__main__':
    C=build(); V,F,tag,uv,mir,ft,side,new,bad,vol=finish(C); print('verts',len(V),'quads',len(F),'non-manifold/open edges',len(bad),'volume l',vol*1000)
    if bad: 
        for e in bad[:12]: print(e,tag[list(e)],V[list(e)].round(3).tolist())
    np.savez(paths.WORK+'cage.npz',V=V,F=F)
