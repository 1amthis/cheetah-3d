"""Standing, looking, sitting, lying and getting up. Trunk keys in the world, feet planted by the leg solver, head held in the world, tail simulated above the ground.
Timing: head turns from the seated wild cheetah (archive clip flickr: 65 deg in 0.4 s, 100 deg in 0.55 s, neck follows 0.4 s later, head rises as it passes the front); sitting down from safari6 3:08 to 3:15;
rising from the sit after cat-11 frames 632 to 692 (domestic cat) and lying down after lion-12 frames 3246 to 3330 (lion): PROXIES, no cheetah footage of either."""
from core import *; from scipy.ndimage import gaussian_filter1d as G1
HIP=(B['femL'][1]+B['femR'][1])/2; BLD=(B['scapL'][1]+B['scapR'][1])/2; HC=B['head'][1]; Z0=TP['ftoeL'][2]; LG=('LH','LF','RH','RF'); sm=lambda u:np.clip(u,0,1)**3*(10-15*np.clip(u,0,1)+6*np.clip(u,0,1)**2)
def curve(keys,t,T,loop=False,sig=.07):
    """monotone curve through (time,value) keys, softened over sig seconds"""
    k=sorted(keys); x=np.array([a for a,_ in k],float); y=np.array([b for _,b in k],float); h=.01; m=int(round(T/h))
    if loop: X=np.r_[x[-3:]-T,x,x[:3]+T]; Y=np.r_[y[-3:],y,y[:3]]; g=np.arange(m)*h; v=(PchipInterpolator(X,Y)(np.clip(g,X[0],X[-1])) if len(x)>1 else np.full(m,y[0])); v=G1(v,sig/h,mode='wrap'); return CubicSpline(np.r_[g,T],np.r_[v,v[0]],bc_type='periodic')(t%T)
    if len(x)==1: return np.full(len(t),y[0])
    g=np.arange(-60,m+61)*h; v=G1(PchipInterpolator(x,y)(np.clip(g,x[0],x[-1])),sig/h,mode='nearest'); return CubicSpline(g,v)(t)
def noise(t,T,seed,f=(1,2,3),loop=True):
    """slow irregular drift made of a few unequal waves that fit the loop"""
    r=np.random.RandomState(seed); return sum(r.uniform(.5,1)/k**.7*np.cos(2*np.pi*(k*t/T+r.rand())) for k in f)/2
def pulse(t,t0,up,hold,down): return np.where(t<t0,0,np.where(t<t0+up,sm((t-t0)/up),np.where(t<t0+up+hold,1,1-sm((t-t0-up-hold)/down))))
def life(F,t,T,loop,blinks=(),ears=(),breath=(.36,1.),tips=(),base=.10,seed=1):
    """secondary motion on top of a clip: blinks (time, length), ear flicks (time, side, kind), breathing (Hz, depth), tail-tip twitches (time, size)"""
    n=len(t); f,d=breath; cyc=max(1,round(f*T)) if loop else f*T; ph=t/T*cyc; r=np.random.RandomState(seed); jit=.05*noise(t,T,seed,(1,2)) if d<1.5 else 0*t; u=(ph+jit)%1; b=np.where(u<.40,sm(u/.40),1-sm((u-.40)/.50)); fl=np.where(u<.40,np.sin(np.pi*np.clip(u/.40,0,1)),0); bl=np.zeros((2,n))
    wr=(lambda a:((t-a+T/2)%T)-T/2) if loop else (lambda a:t-a)
    for a,ln in blinks:
        for s in(0,1): q=wr(a+.006*s); bl[s]=np.maximum(bl[s],pulse(q,0,.075,ln,.17))
    tw=np.zeros((2,n)); pn=np.zeros((2,n)); yw=np.zeros((2,n))
    for a,s,kd in ears:
        q=wr(a); i=0 if s=='L' else 1
        if kd=='flick': e=np.where(q<0,0,np.exp(-np.clip(q,0,9)/.10)*np.sin(2*np.pi*np.clip(q,0,9)*5.2)); tw[i]+=26*e; pn[i]+=.30*np.clip(e,0,1)
        else: w=pulse(q,0,.16,kd,.28); tw[i]+=(34+8*i)*w
    for i,p in enumerate(F):
        for k,s in enumerate('LR'): p['blink'+s]=max(base,float(bl[k][i]))+0.; p['twist'+s]=p.get('twist'+s,0)+float(tw[k][i]); p['pin'+s]=float(np.clip(p.get('pin'+s,0)+pn[k][i],0,1))
        p['breath']=d*float(b[i])-.15*d; p['nostr']=min(1.,.35+.45*d)*float(fl[i]); p['mid']=p.get('mid',0)+.22*d*float(b[i]-.5); p['tz_scapL']=p.get('tz_scapL',0)+.0008*d*float(b[i]); p['tz_scapR']=p.get('tz_scapR',0)+.0008*d*float(b[i])
    for a,A in tips:
        q=wr(a); e=np.where(q<0,0,np.exp(-np.clip(q,0,9)/.32)*np.sin(2*np.pi*np.clip(q,0,9)*1.7))
        for i,p in enumerate(F): p['_tip']=p.get('_tip',0)+A*float(e[i])
class Clip:
    """keys: trunk = {channel:[(t,v)]} with hx,hy,hz (middle of the hips in the world), pelvis, lumbar, mid, chest and yaw_/roll_ of them; feet per leg; head = world height, side, pitch, yaw, roll"""
    def __init__(s,name,T,trunk,feet,head,tail,loop=False,fps=30,sig=.07,view=None,note=''):
        n=int(round(T*fps))+(0 if loop else 1); t=np.arange(n)/fps; cv=lambda k,sg=sig:curve(k,t,T,loop,sg); s.t,s.T,s.n=t,T,n; C={k:cv(v) for k,v in trunk.items()}; F=[]; s.err={}
        for i in range(n):
            p={k:float(v[i]) for k,v in C.items() if k not in('hx','hy','hz','cz')}
            if 'cz' in C:                                                # the back bends as much as it takes to hold the chest at this height
                p['dz']=0.; g=lambda e:(lambda q:(lambda M:(M['thorax']@np.r_[BLD,1])[2]-(M['pelvis']@np.r_[HIP,1])[2])(fk_ax(q)))(dict(p,lumbar=p['lumbar']+.45*e,mid=p['mid']+.35*e,chest=p['chest']+.2*e)); want=float(C['cz'][i]-C['hz'][i]); e_=0.
                for _ in range(5): e_-=(g(e_)-want)/((g(e_+.5)-g(e_-.5))+1e-9)
                p['lumbar']+=.45*e_; p['mid']+=.35*e_; p['chest']+=.2*e_
            h=(fk_ax(p)['pelvis']@np.r_[HIP,1])[:3]; p['dx'],p['dy'],p['dz']=[float(C[k][i]) if k in C else 0. for k in('hx','hy','hz')]-h*[1,1,1]; F.append(p)
        con={}
        for lg in LG:
            G=feet[lg]; a,k=lg[0],'f' if lg[1]=='F' else 'h'; q=1 if a=='L' else -1; L=Leg(k,a); e='ftoe' if k=='f' else 'htoe'; P=np.array(G['at'],float); xy=np.tile(P,(n,1)); z=np.zeros(n); sw=np.zeros(n); up=np.zeros(n); con[lg]=[]; t_on=0.
            for (a0,a1,to,*hh) in G.get('steps',[]):
                u=(t-a0)/(a1-a0); m=(u>0)&(u<1); to=np.array(to,float); w=sm(np.clip((u-.06)/.90,0,1)); xy=np.where((u>0)[:,None],P+(to-P)*w[:,None],xy); hgt=hh[0] if hh else G.get('lift',.06); z[m]=hgt*np.array([float(PchipInterpolator([0,.12,.38,.62,.86,1],[0,.35,1,.86,.22,0])(x)) for x in u[m]]); sw[m]=np.sin(np.pi*u[m]**.8)**2; up[m]=np.sin(np.pi*np.clip(u[m]*1.6,0,1)); con[lg].append((t_on,a0)); t_on=a1; P=to
            con[lg].append((t_on,T-1e-6 if loop else T+1)); me,pa=cv(G['meta']),cv(G['paw']); me=me+G.get('curl',(-30,-46))[0]*sw; pa=pa+G.get('curl',(-30,-46))[1]*sw; bl=cv(G.get('blade',[(0,0)])); bz=cv(G.get('bladez',[(0,0)])); bx=cv(G.get('bladex',[(0,0)])); zr=cv(G.get('z',[(0,0)])); zz=[]
            for i in range(n):
                p=F[i]; M=fk_ax(p)[L.par]; fix={}
                if k=='f': fix={'scap'+a:float(bl[i]),'tz_scap'+a:float(bz[i])-.00004*abs(float(bl[i])),'tx_scap'+a:.00055*float(bl[i])+float(bx[i])}
                Pt=np.array([xy[i,0],xy[i,1]*q,Z0+z[i]+zr[i]+.0008]); 
                if i==0: L.start(M,fix,Pt,me[i],pa[i]); s.x0=L.x.copy(); zz.append(L.x.round(0).tolist())
                sol,r=L.solve(M,fix,Pt,float(me[i]),float(pa[i])); s.err.setdefault(lg,[]).append(r)
                pn='fpaw' if k=='f' else 'hpaw'; mn='carp' if k=='f' else 'meta'
                for _ in range(3):                                       # the planted paw keeps its heading and stays flat while the body turns or leans over it
                    q_=dict(fix); q_.update(sol); R=L.fwd(M,q_)[-1][:3,:3]; dy_,dr_=yaw_(R),rol(R)
                    if abs(dy_)+abs(dr_)<.05: break
                    fix['yaw_'+mn+a]=fix.get('yaw_'+mn+a,0)-.5*dy_; fix['yaw_'+pn+a]=fix.get('yaw_'+pn+a,0)-.5*dy_; fix['roll_'+pn+a]=fix.get('roll_'+pn+a,0)-dr_; sol,r=L.solve(M,fix,Pt,float(me[i]),float(pa[i]))
                s.err[lg][-1]=r
                if k=='f': fix['tx_scap'+a]-=.00055*fix['scap'+a]; fix['tz_scap'+a]+=.00004*abs(fix['scap'+a])
                p.update(fix); p.update(sol); p[('ftoes' if k=='f' else 'htoes')+a]=float(-pa[i]*(1-.9*up[i]))-12*float(sw[i])
                for j,w in enumerate((-1.2,-.4,.4,1.2)): p[f'yaw_{e}{j}{a}']=q*2.2*w*(1-1.3*float(sw[i]))
        H={k:cv(v,.05) for k,v in head.items()}
        for i,p in enumerate(F):
            hb=dict(neck1=float(H['n1'][i]),neckb=float(H['nb'][i]),head=float(H['hd'][i])); p.update(neck(p,float(H['z'][i]),float(H['y'][i]) if 'y' in H else 0.,float(H['pit'][i]),float(H['yaw'][i]) if 'yaw' in H else 0.,float(H['rol'][i]) if 'rol' in H else 0.,hb)); g=float(H['eye'][i]) if 'eye' in H else 0.
            for e in 'LR': p['yaw_eye'+e]=g
            for k in('jaw','throat','belly','pinL','pinR','twistL','twistR'):
                if k in H: p[k]=float(H[k][i])
        s.F=F; s.loop=loop; s.tail=tail; s.c=dict(name=name,fps=n/T if loop else fps,T=T,loop=loop,speed=0.,frames=F,contacts=con,N=T if loop else 1,view=view or {},note=note)
    def done(s,k0=150.,k1=34.,damp=.22,floor=None,**kw):
        life(s.F,s.t,s.T,s.loop,**kw); S=[.06,.28,.52,.78,1.]; ts=[curve([(a,v[0][j]) for a,v in s.tail],s.t,s.T,s.loop,.16) for j in range(5)]; ys=[curve([(a,v[1][j]) for a,v in s.tail],s.t,s.T,s.loop,.16) for j in range(5)]
        for i,p in enumerate(s.F): tp=p.pop('_tip',0.); tailaim(p,S,[float(x[i]) for x in ts],[float(y[i])+w*tp for y,w in zip(ys,(0,0,.15,.6,1.4))])
        q=tailsim(s.F,1/s.c['fps'],s.loop,k0=k0,k1=k1,damp=damp,floor=floor)
        for p,u in zip(s.F,q): p.update(u)
        for k,e in s.err.items():
            if max(e)>.5: print(s.c['name'],k,'reach error mm max %.1f at %.2f s'%(max(e),np.argmax(e)/s.c['fps']))
        return s.c
# ---------------- standing base: feet as after the last two steps of a walk
STF=dict(LH=(-.415,.046),RH=(-.235,.044),LF=(.335,.040),RF=(.392,.038))
HB=dict(n1=[(0,-12)],nb=[(0,-4)],hd=[(0,6)])
STAND=dict(hx=-.376,hz=.648,pelvis=0,lumbar=-1.5,mid=-1.,chest=1.5)
def K(**k): return {a:(v if isinstance(v,list) else [(0,v)]) for a,v in k.items()}
def stfeet(dx=0.,**kw):
    F={}
    for lg,(x,y) in STF.items():
        k=lg[1]; F[lg]=dict(at=(x+dx,y),meta=[(0,{'LH':-19,'RH':-4,'LF':-2,'RF':4}[lg])],paw=[(0,0)]); 
        if k=='F': F[lg].update(blade=[(0,{'LF':-3,'RF':2}[lg])],bladez=[(0,.012)])
    return F
TST=([70,66,44,12,-14],[2,3,2,-3,-8])
def idle(T=8.):
    c=Clip('idle',T,K(hx=[(0,-.376),(2.6,-.372),(5.4,-.380)],hy=[(0,.008),(1.6,.010),(3.4,-.007),(6.4,-.008)],hz=[(0,.647),(2.6,.649),(5.4,.646)],pelvis=[(0,0),(3,.5),(6,-.4)],lumbar=-1.5,mid=-1.,chest=1.5,roll_pelvis=[(0,1.8),(1.6,2.),(3.4,-1.5),(6.4,-1.7)],roll_mid=[(0,-1),(1.6,-1.1),(3.4,.8),(6.4,.9)],yaw_chest=[(0,.6),(2.4,-.8),(5.5,.9)]),stfeet(),
        dict(HB,z=[(0,.860),(2.2,.864),(5.2,.856)],pit=[(0,-5),(2.1,-3.5),(2.4,-6),(5.2,-7),(5.5,-4)],yaw=[(0,0),(2.0,0),(2.35,-9),(5.1,-10),(5.45,3),(7.4,1)],eye=[(0,0),(1.93,0),(2.0,-9),(2.35,-2),(5.03,-1),(5.1,10),(5.45,1),(7.4,0)],throat=[(0,.25)]),[(0,TST),(2.4,([70,64,40,6,-24],[2,5,8,8,6])),(5.2,([71,68,48,18,-4],[1,-2,-6,-12,-16]))],loop=True)
    return c.done(blinks=[(2.02,.03),(5.08,.03),(6.7,.05)],ears=[(3.3,'L','flick'),(4.1,'R',1.1),(6.2,'R','flick')],breath=(.375,1.),tips=[(1.0,14),(6.9,-10)],k0=120.,k1=26.,damp=.16)
def look(T=10.):
    """stands and scans: eyes first, then the head, then the neck; long holds"""
    Y=[(0,0),(1.0,0),(1.42,62),(1.9,70),(3.7,71),(4.25,-24),(4.7,-31),(6.0,-32),(6.38,-66),(6.9,-72),(8.5,-72),(9.02,-4),(10,0)]
    c=Clip('look',T,K(hx=-.376,hy=[(0,.008),(1.5,.012),(3.8,.010),(4.6,-.008),(8.6,-.011),(9.6,.008),(10,.008)],hz=.647,pelvis=0,lumbar=-1.5,mid=-1.,chest=1.5,roll_pelvis=[(0,1.8),(3.8,2.4),(4.8,-1.6),(8.6,-2),(9.6,1.8),(10,1.8)],yaw_mid=[(0,0),(1.2,0),(2.0,5),(3.8,5),(4.7,-3),(6.2,-3),(7.0,-6),(8.6,-6),(9.4,0),(10,0)],yaw_chest=[(0,.6),(1.2,.6),(2.0,6),(3.8,6),(4.7,-3),(6.2,-3),(7.0,-7),(8.6,-7),(9.4,.6),(10,.6)]),stfeet(),
        dict(HB,z=[(0,.860),(1.0,.860),(1.5,.850),(3.7,.846),(3.98,.872),(4.6,.868),(6.0,.878),(6.9,.862),(8.5,.860),(8.75,.874),(9.4,.862),(10,.860)],y=[(0,0),(1.05,0),(2.0,.050),(3.8,.052),(4.7,-.020),(6.1,-.024),(7.0,-.055),(8.6,-.056),(9.5,0),(10,0)],pit=[(0,-5),(1.0,-5),(1.5,-9),(3.7,-10),(4.25,-2),(6.0,-1),(6.6,-7),(8.5,-8),(9.1,-4),(10,-5)],yaw=Y,rol=[(0,0),(1.0,0),(1.5,-4),(3.7,-4),(4.2,2),(6.0,2),(6.6,5),(8.5,5),(9.1,0),(10,0)],
        eye=[(0,0),(.93,0),(1.0,22),(1.36,8),(1.6,2),(3.62,2),(3.70,-24),(4.15,-8),(4.4,0),(5.93,0),(6.0,-20),(6.32,-6),(6.6,0),(8.43,0),(8.5,24),(8.95,8),(9.2,0),(10,0)],throat=[(0,.25)]),[(0,TST),(3,([70,65,42,9,-18],[1,0,-3,-8,-12])),(6,([70,66,46,14,-10],[3,6,8,6,2])),(10,TST)])
    return c.done(blinks=[(.97,.03),(3.68,.03),(5.98,.03),(8.47,.04)],ears=[(1.5,'R',1.2),(2.9,'L','flick'),(4.5,'L',1.),(7.4,'R','flick'),(7.9,'L',.4)],breath=(.40,1.),tips=[(2.2,12),(7.2,-14)],k0=120.,k1=26.,damp=.16)
# ---------------- sitting. SX = where the hips come to rest; hind feet 0.31 m in front of them, metatarsus flat on the ground
SITH=-.350; SITZ=.123; SITF=dict(LH=(-.032,.062),RH=(-.050,.058),LF=(.174,.038),RF=(.192,.036)); FLATM=54.
SIT=dict(hx=SITH,hz=SITZ,pelvis=49,lumbar=23,mid=-26,chest=-14); SITHD=dict(n1=-26,nb=-14,hd=20,z=.845,pit=-4)
TSIT=([34,14,2,0,-1],[6,20,44,76,104])                                     # on the ground, curling round to the left
def keys(ts,**k): return {a:list(zip(ts,v)) for a,v in k.items()}
def sit(T=3.7):
    tk=[0,.30,.75,1.15,1.45,1.9,2.4,2.95,3.35,T]
    trunk=keys(tk,hx=[-.376,-.372,-.362,-.356,-.354,-.352,-.350,-.350,-.350,-.350],hz=[.647,.632,.500,.290,.158,.127,.124,.123,.123,.123],pelvis=[0,3,14,27,34,35,36,42,48,49],lumbar=[-1.5,2,12,21,25,25,25,24,23,23],mid=[-1,-4,-14,-19,-19,-18.5,-18.5,-22.5,-25.5,-26],chest=[1.5,-1,-7,-9,-10,-10,-10,-12,-13.7,-14],belly=[0,.1,.5,.9,1,1,1,1,1,1])
    trunk.update(hy=[(0,.008),(.30,-.008),(.62,.008),(1.2,0),(T,0)],roll_pelvis=[(0,1.8),(.3,-2),(.62,1.6),(1.1,0),(T,0)])
    f=stfeet(); f['LH'].update(steps=[(.10,.44,SITF['LH'],.055)],meta=[(0,-19),(.08,-26),(.45,14),(.9,22),(1.35,FLATM-3),(1.6,FLATM),(T,FLATM)],paw=[(0,0),(.08,-6),(.45,2),(.8,0),(T,0)]); f['RH'].update(steps=[(.42,.74,SITF['RH'],.050)],meta=[(0,-4),(.40,-12),(.75,16),(1.0,24),(1.4,FLATM-3),(1.65,FLATM),(T,FLATM)],paw=[(0,0),(.4,-4),(.75,2),(1.,0),(T,0)])
    f['LF'].update(steps=[(2.52,2.86,SITF['LF'],.045)],meta=[(0,-2),(.8,-8),(1.5,-14),(2.5,-15),(2.88,8),(3.2,0),(T,-1)],blade=[(0,-3),(1.5,6),(2.45,4),(2.9,3),(T,2)],bladex=[(0,0),(2.2,0),(3.0,.014),(T,.014)],bladez=[(0,.012),(1.2,.024),(1.6,.030),(2.6,.010),(3.1,-.004),(T,-.004)])
    f['RF'].update(steps=[(2.08,2.46,SITF['RF'],.045)],meta=[(0,4),(.8,-4),(1.5,-10),(2.05,-10),(2.48,10),(3.0,2),(T,0)],blade=[(0,2),(1.5,9),(2.05,8),(2.5,5),(T,4)],bladex=[(0,0),(2.0,0),(2.8,.014),(T,.014)],bladez=[(0,.012),(1.2,.024),(1.6,.030),(2.6,.010),(3.1,-.004),(T,-.004)])
    head=keys(tk,n1=[-12,-14,-20,-24,-24,-24,-24,-26,-26,-26],nb=[-4,-5,-7,-9,-10,-11,-12,-14,-14,-14],hd=[6,8,14,20,22,22,22,20,20,20],z=[.860,.838,.788,.752,.732,.732,.748,.815,.840,.840],pit=[-5,-7,-12,-14,-13,-10,-8,-5,-4,-4]); head.update(yaw=[(0,0),(.5,0),(1.1,6),(2.2,7),(3.0,0),(T,0)],throat=[(0,.25),(1.4,.2),(T,0)])
    c=Clip('sit',T,trunk,f,head,[(0,TST),(.6,([72,60,40,10,-10],[3,6,10,10,6])),(1.15,([58,40,20,6,-2],[4,10,20,28,30])),(1.6,([38,18,5,1,0],[4,14,32,56,74])),(2.4,TSIT),(T,TSIT)],view=dict(tg=(-.12,0,.42)),note='timing and leaning pause from safari6 3:08 to 3:15')
    return c.done(blinks=[(1.32,.06),(2.9,.03)],ears=[(1.5,'R',.8),(3.1,'L','flick')],breath=(.45,1.2),tips=[(3.0,12)],k0=130.,k1=34.,damp=.24,floor=.032)
def sfeet(F,**m):
    return {lg:dict(at=F[lg],meta=[(0,m[lg][0])],paw=[(0,m[lg][1])],**({'blade':[(0,m[lg][2])],'bladez':[(0,m[lg][3])],'bladex':[(0,m[lg][4] if len(m[lg])>4 else 0)]} if lg[1]=='F' else {})) for lg in F}
def sit_idle(T=8.):
    c=Clip('sit_idle',T,K(**{k:v for k,v in SIT.items() if k not in('mid','hx')},belly=1.,hx=SITH,mid=[(0,-26),(2.8,-25.5),(5.6,-26.6)],hy=0,roll_chest=[(0,0),(2.5,1.2),(5.5,-1.0)],yaw_chest=[(0,0),(2.5,1.5),(5.5,-1.6)]),sfeet(SITF,LH=(FLATM,0),RH=(FLATM,0),LF=(-1,0,2,-.004,.014),RF=(0,0,4,-.004,.014)),
        dict(n1=[(0,-26)],nb=[(0,-14)],hd=[(0,20)],z=[(0,.840),(2.3,.844),(5.3,.835)],y=[(0,0),(2.5,.012),(5.5,-.014)],pit=[(0,-4),(1.8,-3.5),(2.2,-6),(4.9,-7),(5.25,-3),(7.4,-4)],yaw=[(0,0),(1.8,0),(2.2,22),(4.9,24),(5.3,-14),(6.9,-15),(7.3,0)],rol=[(0,0),(2.3,-1.5),(5.4,1.2)],eye=[(0,0),(1.73,0),(1.8,16),(2.15,2),(4.83,0),(4.9,-20),(5.25,-2),(6.83,0),(6.9,10),(7.3,0)],throat=[(0,0)]),[(0,TSIT),(4,([34,14,2,0,-1],[6,20,46,80,116]))],loop=True,view=dict(tg=(-.12,0,.42)),note='head turns after the seated wild cheetah')
    return c.done(blinks=[(1.79,.03),(3.6,.05),(4.88,.03),(6.86,.03)],ears=[(1.1,'L','flick'),(2.6,'R',1.3),(5.9,'L',.7),(4.0,'R','flick')],breath=(.375,1.2),tips=[(.8,20),(3.3,-26),(3.9,18),(6.2,14)],k0=130.,k1=34.,damp=.24,floor=.032)
UPX=.300                                                                    # the animal rises forward: the standing place after the rise is this far in front of the old one
def up_sit(T=2.3):
    """rises from the sit: leans forward over the forefeet, the hindquarters push up, the forefeet walk out"""
    tk=[0,.30,.60,.90,1.20,1.55,1.95,T]; x=UPX
    trunk=keys(tk,hx=[SITH,-.335,-.285,-.215,-.150,-.098,-.078,-.376+x],hz=[.123,.138,.290,.480,.592,.638,.645,.647],pelvis=[49,38,18,4,-3,-3,-1,0],lumbar=[23,22,8,-3,-6,-4,-2,-1.5],mid=[-26,-23,-20,-12,-5,-2,-1,-1],chest=[-14,-14,-12,-6,-1,1,1.5,1.5],belly=[1,1,.8,.5,.2,.05,0,0]); trunk.update(cz=list(zip(tk,[.646,.622,.597,.604,.628,.660,.682,.685])),hy=[(0,0),(.5,.004),(.95,-.012),(1.4,.012),(T,.008)],roll_pelvis=[(0,0),(.9,-2),(1.4,2.),(T,1.8)])
    ST={k:(v[0]+x,v[1]) for k,v in STF.items()}; f=sfeet(SITF,LH=(FLATM,0),RH=(FLATM,0),LF=(2,0),RF=(3,0)) if False else {k:dict(at=SITF[k]) for k in LG}
    f['RF'].update(steps=[(.34,.66,(.395,.038),.060),(1.26,1.56,ST['RF'],.055)],meta=[(0,0),(.32,-20),(.68,18),(1.0,2),(1.24,-20),(1.58,14),(1.9,5),(T,4)],paw=[(0,0),(.22,0),(.33,-12),(.68,4),(.8,0),(1.1,0),(1.25,-12),(1.58,4),(1.7,0),(T,0)],blade=[(0,4),(.33,-6),(.68,10),(1.24,-8),(1.58,8),(T,2)],bladex=[(0,.014),(.7,0),(T,0)],bladez=[(0,-.004),(.7,.020),(T,.012)])
    f['LF'].update(steps=[(.72,1.04,(.500,.038),.060),(1.62,1.92,ST['LF'],.045)],meta=[(0,-1),(.35,-8),(.71,-26),(1.06,18),(1.35,4),(1.62,-6),(1.94,4),(T,-2)],paw=[(0,0),(.55,0),(.71,-14),(1.06,4),(1.2,0),(1.5,0),(1.62,-5),(1.94,2),(T,0)],blade=[(0,2),(.71,-12),(1.06,10),(1.6,0),(T,-3)],bladex=[(0,.014),(.9,0),(T,0)],bladez=[(0,-.004),(.7,.016),(1.1,.020),(T,.012)])
    f['LH'].update(steps=[(1.02,1.30,ST['LH'],.035)] if ST['LH'][0]>SITF['LH'][0] else [(1.40,1.68,ST['LH'],.030)],meta=[(0,FLATM),(.25,FLATM-2),(.7,14),(1.1,-6),(1.38,-10),(1.7,-14),(T,-19)],paw=[(0,0),(T,0)])
    f['RH'].update(steps=[(.98,1.28,ST['RH'],.050)],meta=[(0,FLATM),(.25,FLATM-4),(.6,12),(.95,-22),(1.3,10),(1.7,-1),(T,-4)],paw=[(0,0),(.7,0),(.96,-14),(1.3,3),(1.45,0),(T,0)])
    head=keys(tk,n1=[-26,-24,-22,-18,-15,-13,-12,-12],nb=[-14,-12,-9,-7,-5,-4,-4,-4],hd=[20,24,20,14,9,7,6,6],z=[.840,.785,.750,.755,.790,.832,.856,.860],pit=[-4,-9,-12,-12,-9,-6,-5,-5]); head.update(yaw=[(0,0),(T,0)],throat=[(0,0),(.6,.3),(T,.25)])
    c=Clip('up_sit',T,trunk,f,head,[(0,TSIT),(.35,([38,24,8,0,-2],[4,10,20,34,44])),(.8,([62,48,28,8,-4],[3,8,14,18,18])),(1.4,([72,64,44,14,-8],[2,5,8,8,6])),(T,TST)],view=dict(tg=(.02,0,.42)),note='order after cat-11 (domestic cat): no cheetah footage'); c.c['shift']=x
    return c.done(blinks=[(.25,.05)],ears=[(1.5,'L','flick')],breath=(.45,1.2),tips=[(1.9,12)],k0=130.,k1=34.,damp=.20,floor=.032)
# ---------------- lying on the breastbone, head up, weight a little on the right hip
LIEH=-.415; LIEF=dict(LH=(-.090,.078),RH=(-.120,.054),LF=(.590,.056),RF=(.578,.050)); FLATF=75.
LTK=dict(pelvis=3,lumbar=13,mid=-1,chest=-9,hz=.160,cz=.288); TLIE=([26,8,2,0,-1],[-6,-22,-44,-70,-96])
def lie(T=3.6):
    """stand, haunches down first as in the sit, then the forefeet walk forward and the elbows come down"""
    tk=[0,.30,.75,1.15,1.50,1.95,2.40,2.80,3.15,T]
    trunk=keys(tk,hx=[-.376,-.374,-.372,-.376,-.382,-.388,-.402,-.412,-.415,-.415],hz=[.647,.632,.500,.295,.175,.150,.152,.157,.160,.160],cz=[.687,.684,.668,.640,.612,.520,.385,.303,.288,.288],pelvis=[0,3,14,25,28,22,12,5,3,3],lumbar=[-1.5,2,12,18,20,18,15,13,13,13],mid=[-1,-4,-14,-18,-18,-14,-7,-3,-1,-1],chest=[1.5,-1,-7,-8,-8,-8,-9,-9,-9,-9],belly=[0,.1,.5,.9,1,1,.9,.8,.8,.8])
    trunk.update(hy=[(0,.008),(.30,-.008),(.62,.008),(1.2,0),(T,-.006)],roll_pelvis=[(0,1.8),(.3,-2),(.62,1.6),(1.1,0),(1.6,-3),(2.6,-6),(T,-7)],roll_lumbar=[(0,0),(1.6,0),(2.8,3),(T,3)],roll_mid=[(0,0),(1.6,0),(2.8,3),(T,3)],yaw_chest=[(0,.6),(1.7,-3),(2.3,3),(3.0,0),(T,0)])
    f=stfeet(); f['LH'].update(steps=[(.10,.44,LIEF['LH'],.055)],meta=[(0,-19),(.08,-26),(.45,10),(.9,20),(1.4,FLATM-4),(1.65,FLATM),(T,FLATM)],paw=[(0,0),(.08,-6),(.45,2),(.8,0),(T,0)]); f['RH'].update(steps=[(.42,.74,LIEF['RH'],.050)],meta=[(0,-4),(.40,-12),(.75,10),(1.0,22),(1.45,FLATM-4),(1.7,FLATM),(T,FLATM)],paw=[(0,0),(.4,-4),(.75,2),(1.,0),(T,0)])
    f['RF'].update(steps=[(1.62,1.96,LIEF['RF'],.040)],curl=(-16,-30),meta=[(0,4),(.8,-4),(1.55,-12),(1.98,26),(2.3,46),(2.7,FLATF-4),(3.0,FLATF),(T,FLATF)],blade=[(0,2),(1.5,4),(2.0,10),(2.4,0),(2.8,-13),(T,-16)],bladez=[(0,.012),(1.5,.026),(2.1,.034),(2.8,.016),(T,.012)])
    f['LF'].update(steps=[(2.04,2.36,LIEF['LF'],.034)],curl=(-12,-26),meta=[(0,-2),(.8,-8),(1.5,-12),(2.02,-20),(2.38,48),(2.7,FLATF-4),(3.0,FLATF),(T,FLATF)],blade=[(0,-3),(1.5,0),(2.0,-4),(2.35,6),(2.8,-11),(T,-14)],bladez=[(0,.012),(1.5,.026),(2.1,.034),(2.8,.016),(T,.012)])
    head=keys(tk,n1=[-12,-14,-20,-22,-18,-8,4,12,14,14],nb=[-4,-5,-7,-8,-6,-2,1,3,3,3],hd=[6,8,14,18,14,2,-12,-20,-22,-22],z=[.860,.838,.788,.752,.725,.650,.545,.482,.466,.470],pit=[-5,-7,-12,-13,-13,-14,-12,-7,-5,-5]); head.update(yaw=[(0,0),(1.1,0),(1.7,-5),(2.4,3),(3.0,0),(T,0)],throat=[(0,.25),(1.6,.3),(3.0,.1),(T,.1)])
    c=Clip('lie',T,trunk,f,head,[(0,TST),(.6,([72,60,40,10,-10],[1,0,-2,-6,-8])),(1.15,([58,40,20,6,-2],[-1,-6,-14,-22,-26])),(1.6,([38,18,5,1,0],[-3,-10,-24,-40,-54])),(2.6,TLIE),(T,TLIE)],view=dict(tg=(-.05,0,.42)),note='order and timing after lion-12 (lion): no cheetah footage')
    return c.done(blinks=[(1.32,.06),(2.9,.10)],ears=[(1.5,'R',.8),(3.1,'L','flick')],breath=(.45,1.2),tips=[(3.0,12)],k0=130.,k1=34.,damp=.24,floor=.032)
def lie_idle(T=8.):
    c=Clip('lie_idle',T,K(hx=LIEH,hz=LTK['hz'],cz=[(0,LTK['cz']),(3.,.290),(6.,.287)],pelvis=3,lumbar=13,mid=-1,chest=-9,belly=.8,hy=-.006,roll_pelvis=-7,roll_lumbar=3,roll_mid=3,yaw_chest=[(0,0),(2.5,1.5),(5.5,-1.5)]),sfeet(LIEF,LH=(FLATM,0),RH=(FLATM,0),LF=(FLATF,0,-14,.012),RF=(FLATF,0,-16,.012)),
        dict(n1=[(0,14)],nb=[(0,3)],hd=[(0,-22)],z=[(0,.470),(2.3,.474),(5.3,.463)],y=[(0,0),(2.4,-.014),(5.6,.018)],pit=[(0,-5),(1.6,-4),(2.05,-7),(4.6,-8),(5.05,-3),(7.2,-5)],yaw=[(0,0),(1.6,0),(2.05,-30),(4.6,-32),(5.1,18),(7.0,19),(7.4,0)],rol=[(0,0),(2.1,2),(5.2,-1.5)],eye=[(0,0),(1.53,0),(1.6,-18),(2.0,-2),(4.53,0),(4.6,22),(5.05,3),(6.93,0),(7.0,-12),(7.4,0)],throat=[(0,.1)]),[(0,TLIE),(4,([26,8,2,0,-1],[-6,-22,-46,-76,-108]))],loop=True,view=dict(tg=(-.05,0,.42)))
    return c.done(blinks=[(1.59,.03),(3.4,.14),(4.58,.03),(6.96,.03)],ears=[(1.0,'R','flick'),(2.4,'L',1.4),(5.6,'R',.8),(3.9,'L','flick')],breath=(.375,1.2),tips=[(.9,-22),(3.1,26),(3.8,-18),(6.0,-16)],k0=130.,k1=34.,damp=.24,floor=.032)
UPL=.200
def up_lie(T=2.9):
    """forehand first: the forefeet are drawn back under the chest one after the other, then the hindquarters push up and the animal steps out"""
    tk=[0,.35,.70,1.05,1.35,1.65,2.0,2.4,T]; x=UPL
    trunk=keys(tk,hx=[LIEH,-.412,-.398,-.365,-.320,-.262,-.212,-.182,-.376+x],hz=[.160,.156,.158,.200,.340,.510,.612,.643,.647],cz=[.288,.345,.485,.580,.618,.640,.665,.684,.687],pelvis=[3,8,20,26,16,4,-2,-1,0],lumbar=[13,15,18,20,12,0,-3,-2,-1.5],mid=[-1,-5,-14,-18,-18,-10,-4,-1,-1],chest=[-9,-9,-9,-9,-8,-4,0,1.5,1.5],belly=[.8,.9,1,1,.8,.4,.1,0,0]); trunk.update(hy=[(0,-.006),(.9,0),(1.5,.010),(2.0,-.010),(T,.008)],roll_pelvis=[(0,-7),(.9,-2),(1.5,1),(2.0,-2),(T,1.8)],roll_lumbar=[(0,3),(.9,0),(T,0)],roll_mid=[(0,3),(.9,0),(T,-1)],yaw_chest=[(0,0),(.45,3),(.85,-3),(1.4,0),(T,.6)])
    ST={k:(v[0]+x,v[1]) for k,v in STF.items()}; f={k:dict(at=LIEF[k]) for k in LG}
    f['RF'].update(steps=[(.32,.66,(.330,.040),.050),(1.62,1.94,ST['RF'],.055)],curl=(-14,-30),meta=[(0,FLATF),(.30,40),(.67,14),(1.0,0),(1.60,-24),(1.96,14),(2.3,5),(T,4)],paw=[(0,0),(.5,2),(.7,0),(1.45,0),(1.61,-12),(1.96,4),(2.1,0),(T,0)],blade=[(0,-16),(.3,-10),(.65,6),(1.0,4),(1.6,-10),(1.96,8),(T,2)],bladez=[(0,.012),(.6,.030),(1.2,.020),(T,.012)])
    f['LF'].update(steps=[(.68,1.00,(.340,.040),.055),(2.02,2.32,ST['LF'],.045)],curl=(-14,-30),meta=[(0,FLATF),(.40,46),(.66,26),(1.02,12),(1.4,-2),(2.0,-20),(2.34,8),(T,-2)],paw=[(0,0),(.9,2),(1.1,0),(1.85,0),(2.01,-10),(2.34,3),(2.5,0),(T,0)],blade=[(0,-14),(.64,-6),(1.02,8),(1.5,0),(2.0,-10),(2.34,4),(T,-3)],bladez=[(0,.012),(.6,.034),(1.2,.020),(T,.012)])
    f['LH'].update(steps=[(1.80,2.08,ST['LH'],.030)],meta=[(0,FLATM),(.85,FLATM),(1.2,34),(1.5,6),(1.78,-12),(2.1,-15),(T,-19)],paw=[(0,0),(1.6,0),(1.79,-8),(2.1,2),(2.2,0),(T,0)]); f['RH'].update(steps=[(1.40,1.70,ST['RH'],.050)],meta=[(0,FLATM),(.85,FLATM),(1.15,34),(1.39,2),(1.72,12),(2.1,-1),(T,-4)],paw=[(0,0),(1.2,0),(1.39,-12),(1.72,3),(1.85,0),(T,0)])
    head=keys(tk,n1=[14,8,-8,-20,-20,-16,-13,-12,-12],nb=[3,1,-3,-7,-7,-6,-4,-4,-4],hd=[-22,-14,6,18,17,12,8,6,6],z=[.470,.495,.605,.735,.765,.792,.832,.856,.860],pit=[-5,-9,-13,-13,-12,-10,-7,-5,-5]); head.update(yaw=[(0,0),(T,0)],throat=[(0,.1),(1.0,.3),(T,.25)])
    c=Clip('up_lie',T,trunk,f,head,[(0,TLIE),(.8,TLIE),(1.2,([44,24,8,0,-3],[-5,-14,-26,-40,-50])),(1.6,([64,50,30,8,-5],[-2,-6,-10,-14,-14])),(2.1,([72,64,44,14,-8],[2,4,5,4,0])),(T,TST)],view=dict(tg=(.0,0,.42)),note='order after lion-12 (lion): no cheetah footage'); c.c['shift']=x
    return c.done(blinks=[(.30,.05),(1.5,.03)],ears=[(1.9,'L','flick')],breath=(.45,1.2),tips=[(2.4,12)],k0=130.,k1=34.,damp=.20,floor=.032)
def build(name): return globals()[name]()
