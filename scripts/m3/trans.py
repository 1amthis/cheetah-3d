"""Changes of gait. One phase runs through the whole clip; footfall phases, duty, limb curves and trunk are blended from the finished clips while the speed changes, and every foot is planted in the world, so nothing slides.
Speed follows from how far a foot sweeps back under the body: v = sweep / (duty * stride time), blended with the gait. Names: idle_walk, walk_trot, trot_gallop and back."""
from core import *; from scipy.ndimage import gaussian_filter1d,maximum_filter1d; import clips,gaits,gallop as GA,motions as MO; from ease import ease,VF,VH
LG=('LH','LF','RH','RF'); CV=('meta','paw','blade','bladez','toe'); SK_=('dx','dy','dz','pelvis','lumbar','mid','chest','yaw_pelvis','roll_pelvis','yaw_lumbar','yaw_mid','yaw_chest','roll_lumbar','roll_mid','roll_chest','belly','jaw','throat','pinL','pinR','blinkL','blinkR')
class Gait:
    def __init__(s,name):
        s.name=name; c=clips.get(name); F=c['frames']; n=len(F); N=c['N'] if name!='idle' else 1; HV=[fk_ax(p)['head'] for p in F]; ch={k:np.array([p.get(k,0.) for p in F]) for k in SK_}
        for i,b in enumerate(TB): ch[b]=np.array([p.get(b,0.) for p in F]); ch['yaw_'+b]=np.array([p.get('yaw_'+b,0.) for p in F])
        for i in range(5): ch['tl%d'%i]=np.array([p.get('tl%d'%i,0.) for p in F]); ch['yaw_tl%d'%i]=np.array([p.get('yaw_tl%d'%i,0.) for p in F])
        for k in('neck1','neckb','head'): ch['b_'+k]=np.array([p.get(k,0.) for p in F])
        hc=np.r_[B['head'][1],1]; ch['h_z']=np.array([(M@hc)[2] for M in HV]); ch['h_y']=np.array([(M@hc)[1] for M in HV]); ch['h_pit']=np.array([pit(M[:3,:3]) for M in HV])
        if name=='idle': s.tr=lambda f:{k:float(v[0]) for k,v in ch.items()}; s.T=1.0
        else:                                                              # mean of the strides, as a smooth periodic function of the phase
            L=n//N; m={}
            for k,v in ch.items(): w=v.reshape(N,L).mean(0); m[k]=CubicSpline(np.arange(L+1)/L,np.r_[w,w[0]],bc_type='periodic')
            s.tr=lambda f:{k:float(g(f%1)) for k,g in m.items()}; s.T=c['stridetime']
        s.legs()
    def legs(s):
        s.on={}; s.duty={}; s.xc={}; s.y={}; s.st={}; s.sw={}; s.gx={}; s.gz={}; s.cir={}; nm=s.name
        if nm=='gallop':
            P=GA.GAL; S=P['S']; s.off=.652; s.splay=P['splay']; s.k=(9000.,5000.,.45)
            for lg in LG:
                k='f' if lg[1]=='F' else 'h'; G=P[k]; d=P['duty'][lg]; a=P['xon'][lg]; o=P['on'][lg]-s.off; s.on[lg]=o+{'LF':1.,'RF':1.,'RH':1.,'LH':0.}[lg]; s.duty[lg]=d; s.xc[lg]=a-S*d/2; s.y[lg]=G['y']; s.cir[lg]=.012
                C={q:(per(G[q],1.) if q in G else (lambda t:0.)) for q in CV}; s.st[lg]=lambda x,C=C,d=d:{q:float(C[q](x*d)) for q in CV}; s.sw[lg]=lambda u,C=C,d=d:{q:float(C[q](d+u*(1-d))) for q in CV}
                fx=CubicSpline(np.r_[d,[u for u,_ in G['px']],1.],np.r_[a-S*d,[v for _,v in G['px']],a],bc_type=((1,-S*.92),(1,-S*.92))); fz=CubicSpline(np.r_[d,[u for u,_ in G['pz']],1.],np.r_[0,[v for _,v in G['pz']],0],bc_type=((1,.55),(1,-1.0)))
                s.gx[lg]=lambda u,fx=fx,d=d,a=a:float((fx(d+u*(1-d))+S*(d+u*(1-d))-a)/S); s.gz[lg]=lambda u,fz=fz,d=d:max(0.,float(fz(d+u*(1-d))))
        elif nm=='idle':
            W_=gaits.WALK; s.off=0.; s.splay=0.; s.k=(120.,26.,.16); f=MO.stfeet()
            for lg in LG:
                G=W_['f' if lg[1]=='F' else 'h']; s.on[lg]=W_['on'][lg]; s.duty[lg]=W_['duty'][lg]; s.xc[lg]=G['xmid']; s.y[lg]=MO.STF[lg][1]; s.cir[lg]=G['cir']; g=f[lg]; v=dict(meta=g['meta'][0][1],paw=0.,blade=g.get('blade',[(0,0)])[0][1],bladez=g.get('bladez',[(0,0)])[0][1],toe=0.); s.st[lg]=lambda x,v=v:v; s.sw[lg]=None
        else:
            P=dict(walk=gaits.WALK,trot=gaits.TROT,stalk=gaits.STALK)[nm]; s.off=0.; s.splay=P['splay']; ts=P.get('tsim',{}); s.k=(ts.get('k0',165.),ts.get('k1',52.),ts.get('damp',.17))
            for lg in LG:
                k='f' if lg[1]=='F' else 'h'; G=P[k]; d=P['duty'][lg]; s.on[lg]=P['on'][lg]; s.duty[lg]=d; s.xc[lg]=G['xmid']; s.y[lg]=G['y']; s.cir[lg]=G['cir']; C={q:per(G[q],1.) for q in CV}; s.st[lg]=lambda x,C=C,d=d:{q:float(C[q](x*d)) for q in CV}; s.sw[lg]=lambda u,C=C,d=d:{q:float(C[q](d+u*(1-d))) for q in CV}; s.gx[lg]=lambda u,q=G['q']:float(gaits.swingx(u,q)); s.gz[lg]=lambda u,h=G['h'],k=k:float(h*gaits.HGT[k](u))
            if nm=='trot': s.on.update(RF=1.015)
        s.dm=float(np.mean([s.duty[l] for l in LG])); s.v={'gallop':GA.GAL['S']/GA.GAL['T'],'idle':0.}.get(nm); s.v=P['stride']/P['T'] if s.v is None else s.v; s.sweep=s.dm*s.T*s.v
# w: when speed and trunk change (s); on: when the order of the feet changes (the in-between stride); ph0: phase of the first gait at which the clip starts, found by a search for the smallest foot misses
PLAN=dict(idle_walk=dict(T=1.75,fps=60,ph0=.735,w=(.0,1.15),ear=(0.,1.)),walk_idle=dict(T=2.0,fps=60,ph0=.4,w=(.10,1.9),ear=(0.,1.)),
 walk_trot=dict(T=1.6,fps=60,ph0=.375,w=(.15,1.45),ear=(.2,1.2)),trot_walk=dict(T=1.8,fps=60,ph0=.125,on=(.6,1.4),w=(.15,1.6),ear=(.6,1.8)),
 walk_stalk=dict(T=2.6,fps=60,ph0=.25,w=(.1,2.4),ear=(0.,.8)),stalk_walk=dict(T=2.4,fps=60,ph0=.20,w=(.1,2.2),ear=(.2,1.6)),
 trot_gallop=dict(T=2.0,fps=120,ph0=.625,on=(.8,1.6),w=(.1,1.9),ear=(.1,.9)),gallop_trot=dict(T=2.4,fps=120,ph0=.375,w=(.1,2.2),ear=(1.0,2.4)),
 # the launch follows footage 695 (real time, 10 pictures a second): two hurried crouched steps, both hind feet come under the body, the rump sinks and the chest rises, one long push, first full stretch at 1.0 s, then strides of 0.42, 0.39 and 0.38 s. vk speed (m/s), rk strides per second, wk share of the gallop in trunk and limbs; add: what the launch adds to the trunk
 stalk_gallop=dict(T=2.4,fps=120,ph0=.0,on=(.40,.95),w=(.3,1.4),ear=(.80,1.45),vk=[(-2,.44),(0,.44),(.35,.72),(.70,1.45),(.85,2.3),(1.05,4.7),(1.45,8.0),(1.85,10.3),(2.2,11.2),(2.4,GA.GAL['S']/GA.GAL['T']),(4,GA.GAL['S']/GA.GAL['T'])],rk=[(-2,1/1.5),(0,1/1.5),(.35,1.1),(.70,1.65),(1.0,2.25),(1.4,2.5),(1.8,1/.38),(2.4,1/.38),(4,1/.38)],wk=[(-2,0),(.25,0),(.60,.12),(.80,.45),(1.0,.85),(1.4,1),(4,1)],
  hk=[(-2,0),(.70,0),(1.2,.14),(1.7,.50),(2.3,1),(4,1)],zk=[(0,1),(.8,1),(1.05,.66),(1.5,.72),(2.0,.92),(2.3,1)],add=dict(dz=[(.55,0),(.85,-.080),(.98,-.150),(1.10,-.125),(1.21,-.140),(1.33,-.172),(1.42,-.160),(1.51,-.128),(1.72,-.110),(2.1,-.035),(2.4,0)],pelvis=[(.78,0),(.92,5),(1.02,4),(1.10,9),(1.21,5),(1.31,7),(1.41,5),(1.50,8),(1.62,4),(1.8,3),(2.2,0)],
   tl0=[(.85,0),(1.05,9),(1.6,8),(2.3,0)],tl1=[(.85,0),(1.05,0),(1.6,0),(2.3,0)],tl2=[(.85,0),(1.05,-11),(1.6,-9),(2.3,0)],tl3=[(.85,0),(1.05,-17),(1.6,-14),(2.3,0)],tl4=[(.85,0),(1.05,-15),(1.6,-13),(2.3,0)])))
sm=lambda u:np.clip(u,0,1)**2*(3-2*np.clip(u,0,1)); sm5=lambda u:np.clip(u,0,1)**3*(10-15*np.clip(u,0,1)+6*np.clip(u,0,1)**2)
def build_(name,log=True,**kw):
    a,b=name.split('_'); P={**PLAN[name],**kw}; A,Bg=Gait(a),Gait(b); T,fps=P['T'],P['fps']; h=1/1200; pad=1.4; t=np.arange(int(round((T+2*pad)/h))+1)*h-pad; w0,w1=P['w']; w=sm((t-w0)/(w1-w0)) if 'idle' not in (a,b) else sm5((t-w0)/(w1-w0)); L=lambda x,y:x+(y-x)*w
    D=L(A.dm,Bg.dm); Ts=L(A.T,Bg.T)
    if a=='idle': v=Bg.v*w; rate=np.where(t<0,0.,(.62+.38*w)/Bg.T); ph0=P['ph0']
    elif b=='idle': v=A.v*(1-w); rate=(1-.40*w)/A.T; ph0=P.get('ph0',0.)
    elif 'vk' in P: v,rate,w=(PchipInterpolator(*zip(*P[k]),extrapolate=True)(t) for k in('vk','rk','wk')); ph0=P['ph0']
    else: v=L(A.sweep,Bg.sweep)/(D*Ts); rate=1/Ts; ph0=P.get('ph0',0.)
    ph=np.r_[0,np.cumsum((rate[1:]+rate[:-1])/2*h)]; i0=int(round(pad/h)); ph=ph-ph[i0]+ph0
    if b=='idle':                                                          # stops at the phase where all four feet are down: the right fore lands last
        end=np.ceil(ph[i0+int(1.2/h)]-.735)+.735; ie=np.searchsorted(ph,end); ph=np.minimum(ph,end); w=sm5((t-w0)/((t[ie]-w0)*1.02)); v=A.v*(1-w); T=round(float(t[ie]+.62)*fps)/fps
    X=np.r_[0,np.cumsum((v[1:]+v[:-1])/2*h)]; X-=X[i0]; acc=np.gradient(v,h); n=int(round(T*fps))+1; ix=i0+np.round(np.arange(n)/fps/h).astype(int); phA=ph+A.off; phB=ph+Bg.off; body=[]; HD=[]; earw=sm((t-P['ear'][0])/(P['ear'][1]-P['ear'][0]))
    for i in ix:
        pa,pb=A.tr(phA[i]),Bg.tr(phB[i]); u=float(w[i]); q={k:pa[k]*(1-u)+pb[k]*u for k in pa}; e=float(earw[i])
        for k in('pinL','pinR'): q[k]=pa[k]*(1-e)+pb[k]*e
        if 'hk' in P: g=float(PchipInterpolator(*zip(*P['hk']))(t[i])); q.update({k:pa[k]*(1-g)+pb[k]*g for k in('h_z','h_y','h_pit')})      # the head rises slower than the rest changes
        p={k:v_ for k,v_ in q.items() if k[:2] not in('b_','h_')}; g=float(np.clip(acc[i],-9,9)); p['dz']-=.0016*abs(g); p['pelvis']-=.35*g*(1 if g<0 else .6); p['lumbar']+=.35*g*(1 if g<0 else .6)*.8; [p.__setitem__(k_,p.get(k_,0.)+float(PchipInterpolator(*zip(*kn))(np.clip(t[i],kn[0][0],kn[-1][0])))) for k_,kn in P.get('add',{}).items()]; HD.append(q); body.append(p)     # speeding up lowers the trunk; braking sinks the hindquarters
    wo=sm((t-P['on'][0])/(P['on'][1]-P['on'][0])) if 'on' in P else w      # the order of the feet may change in a shorter time than speed and trunk
    # where every foot should be, frame by frame, before any correction
    TG={}; con={}; BL={}
    for lg in LG:
        s_,k=lg[0],'f' if lg[1]=='F' else 'h'; sd=1 if s_=='L' else -1; c0=TP[('ftoe' if k=='f' else 'htoe')+s_]; on=A.on[lg]+(Bg.on[lg]-A.on[lg])*wo; du=L(A.duty[lg],Bg.duty[lg]); psi=ph-on; kk=np.floor(psi+1e-9).astype(int); loc_=psi-kk; ev=[]
        for m in np.unique(kk):                                            # one entry per stride: touch-down, lift-off, place
            I=np.flatnonzero(kk==m); i1=I[0]; st=I[loc_[I]<du[I]]; i2=st[-1] if len(st) else i1; xm=(1-w[i1])*A.xc[lg]+w[i1]*Bg.xc[lg]; ac=np.clip(np.mean(acc[i1:i2+1]),-9,9); x=X[i1]+xm+.5*(X[i2]-X[i1])-.006*ac*(1 if k=='f' else .6)
            if a=='idle' and m==kk[i0] and loc_[i0]<du[i0]: x=MO.STF[lg][0]
            if b=='idle' and m==kk[-1]: x=X[-1]+MO.STF[lg][0]
            ev.append((m,i1,i2,x))
        E_={m:(i1,i2,x) for m,i1,i2,x in ev}; con[lg]=[(max(0.,t[i1]),t[i2]) for m,i1,i2,x in ev if t[i2]>0 and t[i1]<T]; TG[lg]=[]
        for f,i in enumerate(ix):
            m=kk[i]; i1,i2,x0=E_[m]; u_=float(w[i]); mix=lambda pa,pb:{q:pa[q]*(1-u_)+pb[q]*u_ for q in pa}; y=A.y[lg]*(1-w[i1])+Bg.y[lg]*w[i1]; l=loc_[i]; d=du[i]
            if l<d or m+1 not in E_: x,z,u=x0,0.,None; s1=l/d; c=mix(A.st[lg](min(1,s1)),Bg.st[lg](min(1,s1)))
            else:
                u=(l-d)/(1-d); x1=E_[m+1][2]; y1=A.y[lg]*(1-w[E_[m+1][0]])+Bg.y[lg]*w[E_[m+1][0]]; a_=A if a!='idle' else Bg; b_=Bg if b!='idle' else A; u2=u_ if 'idle' not in(a,b) else 0.; g=a_.gx[lg](u)*(1-u2)+b_.gx[lg](u)*u2; z=a_.gz[lg](u)*(1-u2)+b_.gz[lg](u)*u2; x=x0+(x1-x0)*g; y=y+(y1-y)*float(gaits.swingx(u,1.))+a_.cir[lg]*np.sin(np.pi*u)
                sa=a_.sw[lg](u); sb=b_.sw[lg](u); c={q:sa[q]*(1-u2)+sb[q]*u2 for q in sa}
                if 'idle' in(a,b):                                         # short first and last steps lift less and swing the paw less
                    f_=float(np.clip(abs(x1-x0)/.80,.45,1)); e1=(A if a=='idle' else Bg).st[lg](0); r=sm(u/.25)*sm((1-u)/.25); wi=(1-u_) if a=='idle' else u_; f2=1-(1-f_)*r      # grows in after lift-off and is gone at landing: a sudden start threw the elbow up by 5 cm
                    c={q:(c[q]*f2+e1[q]*(1-f2))*(1-(1-r)*wi)+e1[q]*(1-r)*wi for q in c}; z*=.35+.65*f_
            if u is not None and 'zk' in P: z*=float(np.interp(t[i],*zip(*P['zk'])))
            pw=c['paw']; toe=(-pw if u is None else -pw*(1-min(1,u*7)))+c['toe']; spl=(A.splay*(1-u_)+Bg.splay*u_)*(max(0,1-abs(l-.10)/.10) if u is None else 0)-1.5*np.sin(np.pi*(u or 0)); TG[lg].append([np.array([x-X[i],sd*y,c0[2]+z+.0008]),dict(c),toe,spl,u])
    ts=np.arange(n)/fps; te=ts[-1]-ts; fade=lambda q,r:1-sm(q/r); HA=[]
    # the first and the last frame are exactly frames of the neighbouring clips; what they differ by is taken up in the air (feet) or over a third of a second (trunk, joints)
    if P.get('match'):
        PA,PB=(at(clips.get(g),x) for g,x in P['match'])
        for lg in LG:
            U_=[q[4] for q in TG[lg]]
            for pz,f0,H,HZ,e in((PA,0,*hold(U_),fade(ts,.25)),(PB,n-1,*[q[::-1] for q in hold([None if u is None else 1-u for u in U_[::-1]])],fade(te,.25))):
                P_,me,pa_,bl,bz,to=legstate(pz,lg); P0,c,t0,_,_=TG[lg][f0]; D_=P_-P0; d_=dict(meta=wrap(me-c['meta']),paw=wrap(pa_-c['paw']),blade=bl-c['blade'],bladez=bz-c['bladez']) if lg[1]=='F' else dict(meta=wrap(me-c['meta']),paw=wrap(pa_-c['paw'])); dt_=to-t0; HA.append((lg,D_,H,HZ,d_,dt_,e))
        for lg,D_,H,HZ,d_,dt_,e in HA:
            if 'gallop' in(a,b): e=e*HZ                                     # a difference in the angles of a foot in the air must not reach into the time it stands
            for f,q in enumerate(TG[lg]):
                q[0]=q[0]+D_*[H[f],H[f],HZ[f]]; q[1]={v:x+d_.get(v,0.)*e[f] for v,x in q[1].items()}; q[2]+=dt_*e[f]
        for pz,f0,e in((PA,0,fade(ts,.35)),(PB,n-1,fade(te,.35))):
            q=body[f0]; dq={v:pz.get(v,0.)-q[v] for v in q}
            for f,p in enumerate(body):
                for q_,x_ in dq.items(): p[q_]+=x_*e[f]
    base=body; dP={lg:np.zeros((n,3)) for lg in LG}; low=np.zeros(n); PASS=P.get('passes',4); g_=lambda y,q:gaussian_filter1d(y,q*fps,axis=0,mode='nearest'); est={lg:np.array([q[4] is None for q in TG[lg]]) for lg in LG}; lift={lg:np.array([0. if q[4] is None else float(sm(q[4]/.18)*sm((1-q[4])/.18)) for q in TG[lg]]) for lg in LG}; edge=(1-fade(ts,.15))*(1-fade(te,.15)) if P.get('match') else 1.
    for pas in range(PASS):                                                # a planted foot out of reach lowers the trunk a little; a swinging foot out of reach gets a path it can follow
        body=[dict(p,dz=p['dz']-float(low[f])) for f,p in enumerate(base)]; err={}; off={}
        for lg in LG:
            s_,k=lg[0],'f' if lg[1]=='F' else 'h'; sd=1 if s_=='L' else -1; Lx=Leg(k,s_); e_='ftoe' if k=='f' else 'htoe'; first=True
            for f,(P0,c,toe,spl,u) in enumerate(TG[lg]):
                p=body[f]; Mp=fk_ax(p)[Lx.par]; Pt=P0+dP[lg][f]; fix={}
                if k=='f': fix={'scap'+s_:c['blade'],'tz_scap'+s_:c['bladez']-.00004*abs(c['blade']),'tx_scap'+s_:.00055*c['blade']}
                if first: Lx.start(Mp,fix,Pt,c['meta'],c['paw']); first=False
                sol,r=Lx.solve(Mp,fix,Pt,c['meta'],c['paw'],it=40); ec=(1-w[ix[f]])*(a=='stalk')+w[ix[f]]*(b=='stalk')
                if ec>1e-4: sol,r=crouch(Lx,Mp,fix,sol,Pt,c['meta'],c['paw'],sd,ec)
                err.setdefault(lg,[]).append(r); off.setdefault(lg,[]).append((Lx.fwd(Mp,{**fix,**sol})[-1]@np.r_[Lx.tp,1])[:3]-Pt)
                if k=='f': fix['tx_scap'+s_]-=.00055*fix['scap'+s_]; fix['tz_scap'+s_]+=.00004*abs(fix['scap'+s_])
                p.update(fix); p.update(sol); p[('ftoes' if k=='f' else 'htoes')+s_]=toe
                for j,q in enumerate((-1.2,-.4,.4,1.2)): p[f'yaw_{e_}{j}{s_}']=sd*spl*q
            if log and pas==PASS-1:
                E=np.array(err[lg]); g=lambda m:' '.join('%.2fs:%.0f'%(i/fps,E[i]) for i in np.flatnonzero(m&(E>2)))
                if (E>2).any(): print(name,lg,'reach error mm | standing',g(est[lg]),'| swinging',g(~est[lg]))
        if pas<PASS-1:
            m=np.max([np.where(est[l],err[l],0) for l in LG],0)*1e-3; low+=1.3*np.maximum(g_(maximum_filter1d(m,int(.10*fps)|1),.035),0)*edge
            for l in LG:
                e=np.array(off[l]); e[est[l]]=0; r=np.linalg.norm(e,axis=1); r2=maximum_filter1d(r,int(.05*fps)|1); q=g_(e,.018); q*=np.minimum(3.,g_(r2,.018)/np.maximum(np.linalg.norm(q,axis=1),1e-6))[:,None]; dP[l]+=q*(lift[l]*edge)[:,None]
    swung={}
    if 'stalk' in(a,b):                                                    # deep in the crouch the folded hind limb is swung from its joints, as in the stalk itself
        for lg in('LH','RH'):
            U=[q[4] for q in TG[lg]]; I=np.flatnonzero([u is not None for u in U]); G_=np.split(I,np.flatnonzero(np.diff(I)>1)+1) if len(I) else []; cs=lambda i:(1-w[ix[i]])*(a=='stalk')+w[ix[i]]*(b=='stalk'); S_=[g for g in G_ if g[0]>=2 and g[-1]<=n-3 and np.mean([cs(i) for i in g])>P.get('jsw',.30)]
            for g in S_:
              swung.setdefault(lg,set()).update(g.tolist()); gaits.jointswing(body,Leg('h',lg[0]),[g],None,dict(h=float(max(q[0][2] for q in (TG[lg][i] for i in g))-TP['htoe'+lg[0]][2])*.9+.004))
    if 'gallop' in(a,b) and P.get('match'):                                # the fast limbs are solved once more over the whole clip, tied to the neighbouring clips at both ends
        ga,gb=((clips.get(g),x) for g,x in P['match']); pre=[at(ga[0],ga[1]-k_/fps) for k_ in(2,1,0)]; post=[at(gb[0],gb[1]+k_/fps) for k_ in(0,1,2)]
        for lg in LG:
            Lx=Leg('f' if lg[1]=='F' else 'h',lg[0]); PT=np.array([q[0] for q in TG[lg]])+dP[lg]; WP=np.array([[q[1]['meta'],q[1]['paw']] for q in TG[lg]])
            for f in swung.get(lg,()): R=Lx.fwd(fk_ax(body[f])[Lx.par],{q_:x_ for q_,x_ in body[f].items() if not q_.startswith('Q_')}); PT[f]=(R[-1]@np.r_[Lx.tp,1])[:3]; WP[f]=pit(R[-2][:3,:3]),pit(R[-1][:3,:3])
            ease(body[1:-1],lg,PT[1:-1],WP[1:-1],est[lg][1:-1],fps,pre=pre,post=post,log=log or None)
            for p,z in((body[0],pre[-1]),(body[-1],post[0])): p.update({v+lg[0]:z.get(v+lg[0],0.) for v in(VF if lg[1]=='F' else VH)})
    for p,q in zip(body,HD): p.update(neck(p,q['h_z'],q['h_y'],q['h_pit'],0.,0.,dict(neck1=q['b_neck1'],neckb=q['b_neckb'],head=q['b_head'])))
    wt=w[ix]; kt=[A.k[j]+(Bg.k[j]-A.k[j])*wt for j in range(2)]+[A.k[2]+(Bg.k[2]-A.k[2])*(wt**.4 if b=='gallop' else 1-(1-wt)**.4 if a=='gallop' else wt)];      # the tail stays as firm as the hips swing hard
    q=tailsim(body,1/fps,False,k0=kt[0],k1=kt[1],damp=kt[2],sub=12 if 'gallop' in name else 8)
    for p,u in zip(body,q): p.update(u)
    if P.get('match'):                                                     # what is left (neck, tail, leg joints) fades over the same time
        D2=[({v:pz.get(v,0.)-body[f0].get(v,0.) for v in {*pz,*body[f0]}},e) for pz,f0,e in((PA,0,fade(ts,.35)),(PB,n-1,fade(te,.35)))]; LJ=[v+s_ for v in('arm','fore','carp','fpaw','fem','tib','meta','hpaw','roll_arm','roll_fem','roll_fore','yaw_carp','yaw_fpaw','roll_fpaw','yaw_meta','yaw_hpaw','roll_hpaw') for s_ in 'LR']
        for (d_,e),e2 in zip(D2,(fade(ts,.08),fade(te,.08))):
            for f,p in enumerate(body):
                for q_,x_ in d_.items(): p[q_]=p.get(q_,0.)+x_*float(e2[f] if q_ in LJ else e[f])
    return dict(name=name,fps=fps,T=(n-1)/fps,loop=False,speed=0.,frames=body,contacts=con,lowered=float(low.max()),N=1,v=v[ix],x=X[ix],phase=ph[ix],into=(a,float(phA[ix[0]]%1)),out=(b,float(phB[ix[-1]]%1)),miss={l:(max(e for e,q in zip(err[l],est[l]) if q),max([e for e,q in zip(err[l],est[l]) if not q] or [0.])) for l in LG},residual=max(abs(x) for d_,_ in D2 for v,x in d_.items() if v in LJ) if P.get('match') else None)
def crouch(L,Mp,fix,sol,P,me,pa,sd,e):
    """the limb of the stalk, blended in by e: elbow kept against the ribs with the forearm leaning in to the paw, and the paw level and straight ahead. The error is read from the sideways axis of the paw, so it stays small and steady when the paw hangs straight down or is folded back"""
    s=L.s; x0=L.x.copy(); v0=L.v; r=0.
    if L.k=='f':
        ra=sol['roll_arm'+s]; fix['roll_arm'+s]=(1-e)*ra+e*sd*float(np.degrees(np.arcsin((gaits.STALK['f']['elbow']-.067)/.179))); L.v=('arm','fore','carp','fpaw','roll_fore'); sol,r=L.solve(Mp,fix,P,me,pa,x0=np.r_[x0[:4],0.],it=40)
    mn,pn=('carp','fpaw') if L.k=='f' else ('meta','hpaw'); g=1-(1-e)**1.5
    for _ in range(2):
        R=L.fwd(Mp,{**fix,**sol})[-1][:3,:3]; dy_,dr_=np.degrees(np.arcsin(np.clip([R[1,0],-R[1,2]],-1,1)))*g; g=1. if e>.999 else g*.5; fix['yaw_'+mn+s]=fix.get('yaw_'+mn+s,0)-.5*dy_; fix['yaw_'+pn+s]=fix.get('yaw_'+pn+s,0)-.5*dy_; fix['roll_'+pn+s]=fix.get('roll_'+pn+s,0)-dr_; sol,r=L.solve(Mp,fix,P,me,pa)
    L.v=v0; L.x=x0; return sol,r
def build(name,log=True,**kw):
    c0=build_(name,False,**{**kw,'passes':1}); e=ends(c0); c=build_(name,log,**kw,match=[(e['from'][0],e['from'][1]),(e['to'][0],e['to'][1])]); c.update(start=e['from'][:2],end=e['to'][:2]); return c
def hold(U):
    """how long a foot keeps the offset it starts with: until it is next lifted, or until it lands if it is still early in the air. Second value: the same for the height, which must be gone at the landing"""
    n=len(U); w=np.zeros(n); z=np.zeros(n); f=0; u0=U[0]
    if u0 is not None:
        late=u0>.5
        while f<n and U[f] is not None and (f==0 or U[f]>=U[f-1]): e=1-sm((U[f]-u0)/max(1e-3,1-u0)); z[f]=e; w[f]=1. if late else e; f+=1
        if not late: return w,z
    while f<n and U[f] is None: w[f]=1.; z[f]=1. if u0 is None else 0.; f+=1
    g=f
    while f<n and U[f] is not None and (f==g or U[f]>=U[f-1]): w[f]=1-sm(U[f]); z[f]=w[f] if u0 is None else 0.; f+=1
    return w,z
def legstate(p,lg):
    """toe pivot, world pitch of metapodium and paw, blade angle and lift, toe bend of one leg in a pose"""
    s_,k=lg[0],'f' if lg[1]=='F' else 'h'; M=fk(p); b=[q+s_ for q in CH[k][:-1]]; return (M[IX[b[-1]]]@np.r_[TP[CH[k][-1]+s_],1])[:3],pit(M[IX[b[-2]]][:3,:3]),pit(M[IX[b[-1]]][:3,:3]),p.get('scap'+s_,0.),p.get('tz_scap'+s_,0.),p.get(('ftoes' if k=='f' else 'htoes')+s_,0.)
def at(c,t):
    """pose of a clip at time t (s), between its frames"""
    F=c['frames']; n=len(F); x=t*c['fps']; x=x%n if c['loop'] else min(max(x,0),n-1); i=int(x); f=x-i; a,b=F[i],F[(i+1)%n if c['loop'] else min(i+1,n-1)]; return {k:a.get(k,0.)*(1-f)+b.get(k,0.)*f for k in {*a,*b}} if f>1e-9 else dict(a)
KEYF=lambda c,ph,stride:((ph+stride)%c['N'])*(c['T']/c['N'])
FT_=[b+s for b in('fpaw','hpaw') for s in 'LR']
def place(p):
    M=fk(p); return np.array([(M[IX[b]]@np.r_[TP[('ftoe' if b[0]=='f' else 'htoe')+b[-1]],1])[:3] for b in FT_]+[(M[IX[b]]@np.r_[B[b][1],1])[:3] for b in('pelvis','thorax','head')])
def ends(c):
    """where in the neighbouring clips this change starts and ends (s), and how far feet and trunk are apart there (mm)"""
    o={}
    for w,(g,ph),f in(('from',c['into'],0),('to',c['out'],-1)):
        G=clips.get(g); P=place(c['frames'][f]); ts=[KEYF(G,ph,k) for k in range(G['N'])] if g!='idle' else [0.]; D=[np.linalg.norm(place(at(G,t))-P,axis=1)*1000 for t in ts]; k=int(np.argmin([d.max() for d in D])); o[w]=(g,round(ts[k],4),round(float(D[k][:4].max()),1),round(float(D[k][4:].max()),1))
    return o
def joined(name,lead=1.,tail=1.):
    """the change with a piece of the clip before it and after it, as one film clip"""
    c=clips.get(name); fps=c['fps']; A,Bg=clips.get(c['start'][0]),clips.get(c['end'][0]); na,nb=int(lead*fps),int(tail*fps); F=[at(A,c['start'][1]-(na-i)/fps) for i in range(na)]+c['frames']+[at(Bg,c['end'][1]+(i+1)/fps) for i in range(nb)]; v=np.r_[np.full(na,A['speed']),c['v'],np.full(nb,Bg['speed'])]; x=np.r_[c['x'][0]-A['speed']/fps*np.arange(na,0,-1),c['x'],c['x'][-1]+Bg['speed']/fps*np.arange(1,nb+1)]
    return dict(name=name+'_film',fps=fps,T=(len(F)-1)/fps,loop=False,speed=0.,frames=F,contacts={},v=v,x=x,N=1,cut=(na,na+len(c['frames'])-1))
def smooth(name):
    """largest change of speed from frame to frame (m/s) of feet, trunk and head, in the change itself and at its two joins, beside the same number for the two gaits"""
    c=joined(name); q=np.array([place(p) for p in c['frames']]); q[:,:,0]+=c['x'][:,None]; f=c['fps']; a=np.linalg.norm(np.diff(q,2,axis=0),axis=2)*f; i,j=c['cut']; mid=a[i:j-1]; r=dict(feet=float(mid[:,:4].max()),trunk=float(mid[:,4:].max()),joins=[float(a[k-2:k+1].max()) for k in(i,j)],before=float(a[:i-1].max()),after=float(a[j:].max())); w=np.unravel_index(mid[:,:4].argmax(),mid[:,:4].shape); r['worst']=(FT_[w[1]],round(w[0]/f,2)); return r
if __name__=='__main__':
    import sys
    for nm in sys.argv[1:]: c=build(nm); print(nm,'%.2f s, %.2f m, speed %.2f to %.2f m/s, max acceleration %.1f m/s2, ends at phase %.2f of %s'%(c['T'],c['x'][-1],c['v'][0],c['v'][-1],np.abs(np.gradient(c['v'],1/c['fps'])).max(),c['out'][1],c['out'][0]))
