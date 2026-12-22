"""Changes of gait. One phase runs through the whole clip; footfall phases, duty, limb curves and trunk are blended from the finished clips while the speed changes, and every foot is planted in the world, so nothing slides.
Speed follows from how far a foot sweeps back under the body: v = sweep / (duty * stride time), blended with the gait. Names: idle_walk, walk_trot, trot_gallop and back."""
from core import *; import clips,gaits,gallop as GA,motions as MO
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
                k='f' if lg[1]=='F' else 'h'; G=P[k]; d=P['duty'][lg]; a=P['xon'][lg]; o=P['on'][lg]-s.off; s.on[lg]=o+{'LF':1.,'RF':0.,'RH':1.,'LH':0.}[lg]; s.duty[lg]=d; s.xc[lg]=a-S*d/2; s.y[lg]=G['y']; s.cir[lg]=.012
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
PLAN=dict(idle_walk=dict(T=1.75,fps=30,ph0=.735,w=(.0,1.15),ear=(0.,1.)),walk_idle=dict(T=2.0,fps=30,w=(.10,1.45),ear=(0.,1.)),
 walk_trot=dict(T=1.6,fps=60,w=(.15,1.45),ear=(.2,1.2)),trot_walk=dict(T=1.8,fps=60,w=(.15,1.6),ear=(.6,1.8)),trot_gallop=dict(T=2.0,fps=60,w=(.1,1.9),ear=(.1,.9)),gallop_trot=dict(T=2.4,fps=60,w=(.1,2.2),ear=(1.0,2.4)))
sm=lambda u:np.clip(u,0,1)**2*(3-2*np.clip(u,0,1)); sm5=lambda u:np.clip(u,0,1)**3*(10-15*np.clip(u,0,1)+6*np.clip(u,0,1)**2)
def build(name,log=True):
    a,b=name.split('_'); P=PLAN[name]; A,Bg=Gait(a),Gait(b); T,fps=P['T'],P['fps']; h=1/1200; pad=1.4; t=np.arange(int(round((T+2*pad)/h))+1)*h-pad; w0,w1=P['w']; w=sm((t-w0)/(w1-w0)) if 'idle' not in (a,b) else sm5((t-w0)/(w1-w0)); L=lambda x,y:x+(y-x)*w
    D=L(A.dm,Bg.dm); Ts=L(A.T,Bg.T)
    if a=='idle': v=Bg.v*w; rate=np.where(t<0,0.,(.62+.38*w)/Bg.T); ph0=P['ph0']
    elif b=='idle': v=A.v*(1-w); rate=(1-.40*w)/A.T; ph0=0.
    else: v=L(A.sweep,Bg.sweep)/(D*Ts); rate=1/Ts; ph0=0.
    ph=np.r_[0,np.cumsum((rate[1:]+rate[:-1])/2*h)]; i0=int(round(pad/h)); ph=ph-ph[i0]+ph0
    if b=='idle':                                                          # stops at the phase where all four feet are down: the right fore lands last
        end=np.ceil(ph[i0+int(1.2/h)]-.735)+.735; ie=np.searchsorted(ph,end); ph=np.minimum(ph,end); w=sm5((t-w0)/((t[ie]-w0)*1.02)); v=A.v*(1-w); T=round(float(t[ie]+.62)*fps)/fps
    X=np.r_[0,np.cumsum((v[1:]+v[:-1])/2*h)]; X-=X[i0]; acc=np.gradient(v,h); n=int(round(T*fps))+1; ix=i0+np.round(np.arange(n)/fps/h).astype(int); phA=ph+A.off; phB=ph+Bg.off; body=[]; HD=[]; earw=sm((t-P['ear'][0])/(P['ear'][1]-P['ear'][0]))
    for i in ix:
        pa,pb=A.tr(phA[i]),Bg.tr(phB[i]); u=float(w[i]); q={k:pa[k]*(1-u)+pb[k]*u for k in pa}; e=float(earw[i])
        for k in('pinL','pinR'): q[k]=pa[k]*(1-e)+pb[k]*e
        p={k:v_ for k,v_ in q.items() if k[:2] not in('b_','h_')}; g=float(np.clip(acc[i],-9,9)); p['dz']-=.0016*abs(g); p['pelvis']-=.35*g*(1 if g<0 else .6); p['lumbar']+=.35*g*(1 if g<0 else .6)*.8; HD.append(q); body.append(p)     # speeding up lowers the trunk; braking sinks the hindquarters
    err={}; con={}; est={}
    for lg in LG:
        s_,k=lg[0],'f' if lg[1]=='F' else 'h'; sd=1 if s_=='L' else -1; Lx=Leg(k,s_); e_='ftoe' if k=='f' else 'htoe'; c0=TP[e_+s_]; on=L(A.on[lg],Bg.on[lg]); du=L(A.duty[lg],Bg.duty[lg]); psi=ph-on; kk=np.floor(psi+1e-9).astype(int); loc_=psi-kk; ev=[]
        for m in np.unique(kk):                                           # one entry per stride: touch-down, lift-off, place
            I=np.flatnonzero(kk==m); i1=I[0]; st=I[loc_[I]<du[I]]; i2=st[-1] if len(st) else i1; xm=(1-w[i1])*A.xc[lg]+w[i1]*Bg.xc[lg]; ac=np.clip(np.mean(acc[i1:i2+1]),-9,9); x=X[i1]+xm+.5*(X[i2]-X[i1])-.006*ac*(1 if k=='f' else .6)
            if a=='idle' and m==kk[i0] and loc_[i0]<du[i0]: x=MO.STF[lg][0]
            if b=='idle' and m==kk[-1]: x=X[-1]+MO.STF[lg][0]
            ev.append((m,i1,i2,x))
        E_={m:(i1,i2,x) for m,i1,i2,x in ev}; con[lg]=[(max(0.,t[i1]),t[i2]) for m,i1,i2,x in ev if t[i2]>0 and t[i1]<T]; first=True
        for f,i in enumerate(ix):
            m=kk[i]; i1,i2,x0=E_[m]; u_=float(w[i]); mix=lambda pa,pb:{q:pa[q]*(1-u_)+pb[q]*u_ for q in pa}; y=A.y[lg]*(1-w[i1])+Bg.y[lg]*w[i1]; l=loc_[i]; d=du[i]
            if l<d or m+1 not in E_:
                x,z,u=x0,0.,None; s1=l/d; c=mix(A.st[lg](min(1,s1)),Bg.st[lg](min(1,s1)))
            else:
                u=(l-d)/(1-d); x1=E_[m+1][2]; y1=A.y[lg]*(1-w[E_[m+1][0]])+Bg.y[lg]*w[E_[m+1][0]]; a_=A if a!='idle' else Bg; b_=Bg if b!='idle' else A; u2=u_ if 'idle' not in(a,b) else 0.; g=a_.gx[lg](u)*(1-u2)+b_.gx[lg](u)*u2; z=a_.gz[lg](u)*(1-u2)+b_.gz[lg](u)*u2; x=x0+(x1-x0)*g; y=y+(y1-y)*float(gaits.swingx(u,1.))+a_.cir[lg]*np.sin(np.pi*u)
                sa=a_.sw[lg](u); sb=b_.sw[lg](u); c={q:sa[q]*(1-u2)+sb[q]*u2 for q in sa}
                if 'idle' in(a,b):                                        # short first and last steps lift less and swing the paw less
                    f_=float(np.clip(abs(x1-x0)/.80,.45,1)); e1=(A if a=='idle' else Bg).st[lg](0); r=sm(u/.25)*sm((1-u)/.25); wi=(1-u_) if a=='idle' else u_
                    c={q:(c[q]*f_+e1[q]*(1-f_))*(1-(1-r)*wi)+e1[q]*(1-r)*wi for q in c}; z*=.35+.65*f_
            p=body[f]; Mp=fk_ax(p)[Lx.par]; fix={}
            if k=='f': fix={'scap'+s_:c['blade'],'tz_scap'+s_:c['bladez']-.00004*abs(c['blade']),'tx_scap'+s_:.00055*c['blade']}
            Pt=np.array([x-X[i],sd*y,c0[2]+z+.0008])
            if first: Lx.start(Mp,fix,Pt,c['meta'],c['paw']); first=False
            sol,r=Lx.solve(Mp,fix,Pt,c['meta'],c['paw'],it=40); err.setdefault(lg,[]).append(r); est.setdefault(lg,[]).append(u is None)
            if k=='f': fix['tx_scap'+s_]-=.00055*fix['scap'+s_]; fix['tz_scap'+s_]+=.00004*abs(fix['scap'+s_])
            p.update(fix); p.update(sol); pw=c['paw']; p[('ftoes' if k=='f' else 'htoes')+s_]=(-pw if u is None else -pw*(1-min(1,u*7)))+c['toe']; spl=(A.splay*(1-u_)+Bg.splay*u_)*(max(0,1-abs(l-.10)/.10) if u is None else 0)-1.5*np.sin(np.pi*(u or 0))
            for j,q in enumerate((-1.2,-.4,.4,1.2)): p[f'yaw_{e_}{j}{s_}']=sd*spl*q
        if log:
            E=np.array(err[lg]); S_=np.array(est[lg]); g=lambda m:' '.join('%.2fs:%.0f'%(i/fps,E[i]) for i in np.flatnonzero(m&(E>2)))
            if (E>2).any(): print(name,lg,'reach error mm | standing',g(S_),'| swinging',g(~S_))
    for p,q in zip(body,HD): p.update(neck(p,q['h_z'],q['h_y'],q['h_pit'],0.,0.,dict(neck1=q['b_neck1'],neckb=q['b_neckb'],head=q['b_head'])))
    kt=[np.exp(np.log(A.k[j])+(np.log(Bg.k[j])-np.log(A.k[j]))*w[ix]) for j in range(3)]; q=tailsim(body,1/fps,False,k0=kt[0],k1=kt[1],damp=kt[2],sub=24 if 'gallop' in name else 8)
    for p,u in zip(body,q): p.update(u)
    return dict(name=name,fps=fps,T=(n-1)/fps,loop=False,speed=0.,frames=body,contacts=con,N=1,v=v[ix],x=X[ix],phase=ph[ix],into=(a,float(phA[ix[0]]%1)),out=(b,float(phB[ix[-1]]%1)))
if __name__=='__main__':
    import sys
    for nm in sys.argv[1:]: c=build(nm); print(nm,'%.2f s, %.2f m, speed %.2f to %.2f m/s, max acceleration %.1f m/s2, ends at phase %.2f of %s'%(c['T'],c['x'][-1],c['v'][0],c['v'][-1],np.abs(np.gradient(c['v'],1/c['fps'])).max(),c['out'][1],c['out'][0]))
