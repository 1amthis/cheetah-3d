"""Symmetrical gaits built from the measured footfalls. walk(): two strides per loop, each a little different, left and right a little different.
Phase 0 = left hind touches down. Numbers marked M come from REFERENCES.md (clips 688 and 696) or from the fitted photos n618, n151, n569, o61."""
from core import *
def swingx(u,q=.86): u=np.clip(u,0,1)**q; return u**3*(10-15*u+6*u*u)
HGT={'f':PchipInterpolator([0,.14,.34,.52,.70,.86,.95,1],[0,.50,.92,1,.82,.42,.12,0]),'h':PchipInterpolator([0,.14,.34,.55,.75,.90,1],[0,.55,1,.80,.36,.09,0])}
def legs(par,phi,N,body,rng):
    """body: list of pose dicts holding trunk angles. returns the pose dicts with legs, and the contact list per leg {name:[(t_on,t_off)...]}"""
    n=len(phi); S,T=par['stride'],par['T']; err={}; con={}
    for lg in('LH','LF','RH','RF'):
        s,k=lg[0],'f' if lg[1]=='F' else 'h'; q=1 if s=='L' else -1; L=Leg(k,s); G=par[k]; el=G.get('elbow'); L.v=('arm','fore','carp','fpaw','roll_fore') if el else L.v; ph,d=par['on'][lg],par['duty'][lg]; e=G['n']; c0=TP[('ftoe' if k=='f' else 'htoe')+s]
        dph=rng.randn(N)*par['jph']; dx=rng.randn(N)*par['jx']; dh=1+rng.randn(N)*par['jh']; dy=rng.randn(N)*par['jy']; on=[ph+m+dph[m] for m in range(N)]; off=[ph+m+d+dph[m]*.4+rng.randn()*par['jph']*.5 for m in range(N)]; con[lg]=[(a%N,b%N) for a,b in zip(on,off)]
        xon=[G['xmid']+S*d/2+dx[m] for m in range(N)]; ylat=[q*(G['y']+dy[m]) for m in range(N)]
        cm,cp,cs,cz,ct=(per(G[a],1.) for a in('meta','paw','blade','bladez','toe')) ; xs=[]
        for i in list(range(n))*2:                                        # second pass starts from a settled solution
            t=phi[i]; m=max((j for j in range(-1,N+1)),key=lambda j:(on[j%N]+(j-j%N)<=t+1e-9,j)); a=on[m%N]+(m-m%N); b=off[m%N]+(m-m%N); m1=m+1; a1=on[m1%N]+(m1-m1%N)
            if t<=b: st=(t-a)/(b-a); u=None; loc_=st*d; x=xon[m%N]-(t-a)*S; z=0.; y=ylat[m%N]
            else:
                u=(t-b)/(a1-b); loc_=d+u*(1-d); x0=xon[m%N]-(b-a)*S; x1=xon[m1%N]; tt=(t-b); x=x0-tt*S+(x1-x0+(a1-b)*S)*swingx(u,G['q']); z=G['h']*dh[m%N]*float(HGT[k](u)); y=ylat[m%N]+(ylat[m1%N]-ylat[m%N])*float(swingx(u,1.))+q*G['cir']*np.sin(np.pi*u)
            p=body[i]; Mp=fk_ax(p)[L.par]; fix={}
            if k=='f': fix={'scap'+s:float(cs(loc_)),'tz_scap'+s:float(cz(loc_)),'tx_scap'+s:.00055*float(cs(loc_))}; fix['tz_scap'+s]-=.00004*abs(fix['scap'+s])
            if el: fix['roll_arm'+s]=q*float(np.degrees(np.arcsin((el-.067)/.179)))   # crouched: the elbow stays against the ribs, the forearm leans in to the paw
            pw=float(cp(loc_)); P=np.array([x,y,c0[2]+z+G.get('z0',.0008)]); sol,r=L.solve(Mp,fix,P,float(cm(loc_)),pw,x0=None if (i or xs) else G['x0'])
            if par.get('flat'):                                           # deep crouch: the paw keeps its heading and stays level although the limb leans
                mn,pn=('carp','fpaw') if k=='f' else ('meta','hpaw')
                for _ in range(2): R=L.fwd(Mp,{**fix,**sol})[-1][:3,:3]; dy_,dr_=yaw_(R),rol(R); fix['yaw_'+mn+s]=fix.get('yaw_'+mn+s,0)-.5*dy_; fix['yaw_'+pn+s]=fix.get('yaw_'+pn+s,0)-.5*dy_; fix['roll_'+pn+s]=fix.get('roll_'+pn+s,0)-dr_; sol,r=L.solve(Mp,fix,P,float(cm(loc_)),pw)
            xs.append(1); err.setdefault(lg,{})[i]=(r,u is None)
            if k=='f': fix['tx_scap'+s]-=.00055*fix['scap'+s]; fix['tz_scap'+s]+=.00004*abs(fix['scap'+s])
            p.update(fix); p.update(sol); tn=('ftoes' if k=='f' else 'htoes')+s; tc=float(ct(loc_)); p[tn]=-pw+tc if u is None else -pw*(1-min(1,u*6))+tc
            spl=par['splay']*(max(0,1-abs(loc_-.10)/.10) if u is None else 0)+(-1.5 if u is not None else 0)*np.sin(np.pi*(u or 0))
            for j,w in enumerate((-1.2,-.4,.4,1.2)): p[f'yaw_{e}{j}{s}']=q*spl*w
        if k in par.get('jswing',''): jointswing(body,L,[(np.flatnonzero([(((t-a)%N)>(b-a)) and ((t-a)%N)<(a2-a)%N+1e-9 if N>1 else ((t-a)%N)>(b-a) for t in phi])) for a,b,a2 in zip(on,off,on[1:]+[on[0]+N])],par,G)
    return err,con
def jointswing(body,L,swings,par,G):
    """the folded limb of a deep crouch would whip through its narrowest point if the paw were driven along a path; here the joints themselves swing smoothly from lift-off to landing and only the fold is chosen, so that the paw clears the ground"""
    n=len(body); s=L.s; nm=[b+s for b in(('fem','tib','meta','hpaw') if L.k=='h' else ('arm','fore','carp','fpaw'))]; ex=[a+b for a in('yaw_','roll_') for b in nm if any(a+b in p for p in body)]
    for I in swings:
        if not len(I): continue
        g=np.flatnonzero(np.diff(I)>1); I=np.r_[I[g[0]+1:],I[:g[0]+1]+n] if len(g) else I; i0,i1=I[0]-1,I[-1]+1; m=i1-i0; u=(I-i0)/m; H={}
        for b in nm+ex+(['tx_scap'+s,'tz_scap'+s,'scap'+s] if L.k=='f' else []):
            v=[body[j%n].get(b,0.) for j in(i0-1,i0,i1,i1+1)]; a,c,va,vc=v[1],v[2],(v[1]-v[0])*m*.6,(v[3]-v[2])*m*.6; q=np.stack([u**3*(10-15*u+6*u*u)]*1)[0]; H[b]=a+(c-a)*q+va*(u*(1-u)**3*(1+3*u))-vc*((1-u)*u**3*(1+3*(1-u)))
        from scipy.optimize import least_squares
        lift=G['h']*np.clip(np.sin(np.pi*np.clip(u,0,1)**.8),0,None)**.8; Mp=[fk_ax(body[j%n])[L.par] for j in I]; BS=np.stack([16*u**2*(1-u)**2,48*u**3*(1-u)**2*1.0,48*u**2*(1-u)**3*1.0]); tw=[*nm[:3]]      # three smooth bumps per joint
        def at(x): c=x.reshape(3,3)*10; return {b:H[b]+(c[tw.index(b)]@BS if b in tw else 0) for b in H}
        def hgt(q): return np.array([(L.fwd(Mp[f],{b:q[b][f] for b in q})[-1]@np.r_[L.tp,1])[2]-L.tp[2] for f in range(len(I))])
        def res(x):
            q=at(x); full=[np.r_[body[(i0-1)%n].get(b,0.),body[i0%n].get(b,0.),q[b],body[i1%n].get(b,0.),body[(i1+1)%n].get(b,0.)] for b in nm]; return np.r_[(hgt(q)-lift)*1000/4,x*.35,np.concatenate([np.diff(v,2)/5 for v in full])]
        s_=least_squares(res,np.zeros(9),diff_step=1e-3); q=at(s_.x); z=hgt(q)
        for f,j in enumerate(I): body[j%n].update({b:float(q[b][f]) for b in q})
        print('  joint swing',L.k,s,'frames',len(I),'paw height mm',(z*1000).round(0).astype(int),'wanted',(lift*1000).round(0).astype(int))
WALK=dict(stride=.80,T=1.0,jph=.007,jx=.007,jh=.07,jy=.003,splay=3.6,
 on=dict(LH=0.,LF=.205,RH=.51,RF=.708),duty=dict(LH=.775,LF=.735,RH=.76,RF=.745),              # M: 688 and 696
 f=dict(n='ftoe',xmid=.352,y=.037,h=.088,cir=.006,q=.62,x0=[20,30,0,0,0],
   meta=[(0,31),(.07,20),(.18,8),(.34,-2),(.50,-6),(.62,-13),(.69,-22),(.745,-42),(.78,-72),(.812,-70),(.85,-30),(.89,8),(.935,28),(.975,34)],
   paw=[(0,2),(.04,0),(.30,0),(.52,0),(.62,-7),(.70,-26),(.745,-52),(.785,-90),(.83,-86),(.87,-44),(.91,-12),(.95,8),(.98,10)],
   blade=[(0,12),(.12,8),(.30,-2),(.50,-11),(.66,-17),(.75,-19),(.84,-10),(.92,5)],
   bladez=[(0,.005),(.10,.020),(.28,.040),(.48,.038),(.66,.014),(.80,-.010),(.92,-.008)],
   toe=[(0,0),(.55,0),(.74,0),(.82,-16),(.90,-14),(.97,5)]),
 h=dict(n='htoe',xmid=-.425,y=.043,h=.055,cir=.004,q=.86,x0=[10,0,10,0,0],
   meta=[(0,17),(.06,11),(.14,1),(.30,-11),(.48,-23),(.59,-29),(.69,-39),(.775,-55),(.83,-70),(.88,-58),(.93,-18),(.97,10)],
   paw=[(0,2),(.04,0),(.30,0),(.48,0),(.59,-6),(.69,-23),(.775,-52),(.83,-78),(.88,-66),(.93,-22),(.97,6)],
   blade=[(0,0),(.5,0)],bladez=[(0,0),(.5,0)],toe=[(0,0),(.55,0),(.77,0),(.84,-14),(.92,-12),(.975,4)]),
 z=(-.036,-.018),bob=(.0065,.0075),sway=(.009,.011),pyaw=4.0,tyaw=3.2,proll=2.6,troll=2.2,ppit=.7,
 spine=dict(lumbar=-1.5,mid=-1.0,chest=1.5),neck=dict(neck1=-22,neckb=-7,head=8),hz=-.170,hpit=-17.,tailaim=([.06,.28,.52,.78,1.],[72,63,34,3,-16]),tyr=0.,tsw=dict(yaw=(2.6,2.6,3.2,3.6,3.),up=(.7,.8,1.4,1.7,2.2),lag=.18,irr=.28),throat=.45,tsim=dict(k0=140.,k1=30.,damp=.12))
def remap(keys,d0,d1): return [(round(p*d1/d0,4) if p<=d0 else round(d1+(p-d0)*(1-d1)/(1-d0),4),v) for p,v in keys]
def rel(P,k,d0,d1,**kw):
    G=dict(P[k]); [G.__setitem__(a,remap(G[a],d0,d1)) for a in('meta','paw','blade','bladez','toe')]; G.update(kw); return G
def scale(keys,f): return [(p,v*(f(p) if callable(f) else f)) for p,v in keys]
# trot: diagonal pairs nearly together, a short time with no foot down. No cheetah trot in the footage: timing from general trotting mammals, limb shapes from the walk
TROT=dict(WALK,name='trot',stride=1.32,T=.47,jph=.004,jx=.010,jh=.06,splay=5.,on=dict(LH=0.,RF=.015,RH=.50,LF=.517),duty=dict(LH=.44,RF=.42,RH=.435,LF=.425),
 f=rel(WALK,'f',.74,.422,xmid=.338,h=.105,q=.70,y=.034),h=rel(WALK,'h',.768,.437,xmid=-.375,h=.105,q=.80,y=.038),z=(-.030,-.032),bob=(.014,.015),lag=(.205,.20),sway=(.004,.005),pyaw=3.2,tyaw=2.6,proll=1.6,troll=1.4,ppit=1.2,hz=-.085,hfol=.35,hpit=-6.,neck=dict(neck1=-20,neckb=-7,head=12),tailaim=([.12,.45,.78,1.],[52,38,8,-6]),tyr=3.,ears={'pinL':.50,'pinR':.45},throat=.45)
TROT.update(tsw=dict(yaw=(1.4,1.6,2.0,2.2,2.),up=(.8,1.2,1.2,1.2,1.6),lag=.20,irr=.20)); TROT.pop('tsim')
# stalk: footage 695 frames 1 to 6 (posture and order; that animal is already hurrying, two strides a second, so the slow pace here is a choice)
STALK=dict(WALK,name='stalk',stride=.66,T=1.50,jph=.010,jx=.008,jh=.10,splay=4.5,on=dict(LH=0.,LF=.215,RH=.505,RF=.722),duty=dict(LH=.775,LF=.765,RH=.765,RF=.77),
 f=rel(WALK,'f',.74,.787,xmid=.400,h=.070,q=.72,y=.046),h=rel(WALK,'h',.768,.805,xmid=-.330,h=.045,q=.86,y=.052),z=(-.302,-.317),bob=(.004,.005),sway=(.009,.010),pyaw=4.4,tyaw=3.4,proll=3.,troll=2.6,ppit=.6,pel0=-5.,hz=-.430,hfol=.1,hpit=3.,cpit=-7.,neck=dict(neck1=-24,neckb=-2,head=6),tailaim=([.12,.45,.78,1.],[57,33,2,-10]),tyr=1.6,ears={'pinL':.10,'pinR':.12},throat=1.)
STALK['h'].update(meta=[(0,25),(.06,19),(.15,10),(.30,-2),(.47,-13),(.60,-22),(.69,-30),(.77,-38),(.82,-42),(.865,-36),(.905,-22),(.945,0),(.975,18)],paw=[(0,2),(.04,0),(.31,0),(.49,0),(.60,-5),(.69,-17),(.77,-36),(.82,-50),(.865,-46),(.91,-26),(.96,2)],h=.040,q=.92); STALK.update(tsw=dict(yaw=(1.4,1.4,1.8,2.2,2.2),up=(.4,.5,.9,1.2,2.2),lag=.20,irr=.35)); STALK.pop('tsim'); STALK['flat']=True; STALK['jswing']='h'; STALK['f'].update(h=.045,q=.70,bladez=[(0,.016),(.10,.036),(.26,.056),(.50,.058),(.70,.040),(.80,.026),(.92,.012)],blade=[(0,21),(.10,14),(.30,1),(.52,-10),(.70,-16),(.79,-12),(.85,8),(.90,25),(.95,26)],      # the blade swings well forward, so the elbow need not drop below the chest while the paw passes
 meta=[(0,31),(.074,20),(.19,8),(.35,-2),(.52,-6),(.645,-13),(.715,-20),(.768,-34),(.80,-54),(.84,-58),(.875,-32),(.912,2),(.95,26),(.98,33)],paw=[(0,2),(.04,0),(.30,0),(.54,0),(.645,-6),(.725,-16),(.768,-32),(.80,-66),(.84,-68),(.88,-34),(.918,-2),(.955,10),(.985,10)])
def walk(par=WALK,N=2,fps=30,seed=4,log=True):
    rng=np.random.RandomState(seed); T=par['T']; n=int(round(N*T*fps)); phi=np.arange(n)/n*N; P=par; on=P['on']; C=lambda x,c:np.cos(2*np.pi*(x-c)); body=[]
    ch=(B['scapL'][1]+B['scapR'][1])/2; amp=1+rng.randn(N)*.10; A=per([(m+.5,amp[m]) for m in range(N)]+[(m,1) for m in range(N)],N) if N>1 else (lambda t:1.)
    for i in range(n):
        t=phi[i]; a=float(A(t)); lg=P.get('lag',(.085,.075)); hz=P['z'][0]-P['bob'][0]*a*C(2*t,2*(on['LH']+lg[0])); cz=P['z'][1]-P['bob'][1]*a*C(2*t,2*(on['LF']+lg[1]))       # the trunk is lowest just after each foot takes the weight
        hy=P['sway'][0]*C(t,on['RH']-.12); cy=P['sway'][1]*C(t,on['RF']-.13)                                   # over the standing leg
        p=dict(dz=hz,dy=hy,pelvis=P.get('pel0',0.)+P['ppit']*C(2*t,2*(on['LH']+.21)),yaw_pelvis=-P['pyaw']*a*C(t,on['LH']+.02),roll_pelvis=P['proll']*a*C(t,on['RH']-.11)); p.update(P['spine'])
        s=spine(p,ch[2]+cz,cy,P.get('cpit',0.)+.6*C(2*t,2*(on['LF']+.30)),-P['tyaw']*a*C(t,on['LF']+.02),P['troll']*a*C(t,on['RF']-.13),P['spine']); p.update(s); body.append(p)
    err,con=legs(P,phi,N,body,rng); hc=B['head'][1]
    for i,p in enumerate(body):                                          # head: one fifth of the chest's bob is let through, plus a slow, very small drift
        t=phi[i]; cz=-P['bob'][1]*C(2*t,2*(on['LF']+P.get('lag',(0,.11))[1]+.02)); p.update(neck(p,hc[2]+P['hz']+P.get('hfol',.2)*cz,.15*P['sway'][1]*C(t,on['RF']-.10),P['hpit']+.7*C(2*t,2*(on['LF']+.20)),.5*C(t/N,.3),.4*C(t,on['RF']),P['neck'])); p.update(P['tail']) if 'tail' in P else tailaim(p,*P['tailaim'],[P.get('tyr',2.)*C(t,on['LH']+.10)+q*bool(P.get('tyr')) for q in np.interp(P['tailaim'][0],[.12,.45,.78,1.],[0,1.5*C(t/N,.2),3*C(t/N,.35),5*C(t/N,.5)])])
        w=P.get('tsw')
        if w:                                                            # the tail swings to the side once per stride, later the further out, stronger on one stride than on the next; the end also rises and sinks
            g=1+w['irr']*C(t/N,.30)+.10*C(t/N,.05); h0=on['LH']+w['lag']; e=dict(yaw_tl0=w['yaw'][0]*g*C(t,h0),yaw_tl1=w['yaw'][1]*g*C(t,h0+.10)+.6,yaw_tl2=w['yaw'][2]*g*C(t,h0+.21)+1.2*C(t/N,.2),yaw_tl3=w['yaw'][3]*g*C(t,h0+.31)+1.6*C(t/N,.55),yaw_tl4=w['yaw'][4]*C(t,h0+.40),
             tl0=w['up'][0]*C(2*t,2*(on['LH']+.16)),tl1=w['up'][1]*C(2*t,2*(on['LH']+.24)),tl2=w['up'][2]*C(t,h0+.33)+w['up'][2]*.8*C(t/N,.62),tl3=w['up'][3]*C(t,h0+.42)+w['up'][3]*.8*C(t/N,.70),tl4=w['up'][4]*C(t,h0+.50)+w['up'][4]*C(t/N,.80))
            for k_,v in e.items(): p[k_]=p.get(k_,0)+v
        p.update(blinkL=.10,blinkR=.10); p.update(P.get('ears',{})); p.update(throat=P.get('throat',0.))
    q=tailsim(body,N*T/n,True,**P.get('tsim',{}))
    for p,u in zip(body,q): p.update(u)
    if log:
        for k,e in err.items(): st=[v[0] for v in e.values() if v[1]]; sw=[v[0] for v in e.values() if not v[1]]; print(k,'reach error mm: stance max %.2f  swing max %.2f'%(max(st),max(sw)))
    return dict(name=P.get('name','walk'),fps=n/(N*T),T=N*T,loop=True,speed=P['stride']/T,stride=P['stride'],frames=body,contacts=con,N=N,stridetime=T)
# the hip is only 37 cm up and the thigh 29 cm long, so a thigh that hangs vertically puts the knee 8 cm from the ground. The hind foot therefore works further forward and the heel comes up more: the thigh keeps pointing forward and the knee stays 13 cm up (joint)
STALK['h'].update(xmid=-.245,meta=[(a,round(v-15*float(np.interp(a,[0,.30,.60,.77,.865,.945,1],[0,.1,.6,1,.8,.2,0])),1)) for a,v in STALK['h']['meta']]); STALK['f']['elbow']=.084; STALK['z']=(-.295,-.317)
if __name__=='__main__':
    import time; t=time.time(); c=walk(); print('frames',len(c['frames']),'s',round(time.time()-t,1)); F=c['frames']
    for k in('armL','foreL','carpL','fpawL','roll_armL','scapL','femL','tibL','metaL','hpawL','roll_femL','neck1','neckb','head','lumbar','mid','chest','yaw_chest'): v=np.array([p.get(k,0) for p in F]); print(k.ljust(10),v[::4].round(0).astype(int).tolist(),'max step',np.abs(np.diff(np.r_[v,v[0]])).max().round(1))
