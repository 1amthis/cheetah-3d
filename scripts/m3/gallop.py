"""Rotary gallop. Phase 0 = middle of the extended flight (as in clip 697): LF .10, RF .27, gathered flight, RH .56, LH .70, extended flight.
Trunk, tail and swing-leg targets come from the eight poses fitted to clip 697; stance feet are planted by the leg solver."""
from core import *
from ease import ease
PH=[.12,.25,.38,.52,.65,.78,.85,.99]
K=lambda v:per(list(zip(PH,v)),1.)
GAL=dict(name='gallop',T=.38,S=4.30,
 on=dict(LF=.10,RF=.272,RH=.56,LH=.702),duty=dict(LF=.205,RF=.158,RH=.20,LH=.205),xon=dict(LF=.80,RF=.70,RH=.07,LH=.11),
 pelvis=[-43,-25,2,20,6,-19,-36,-51],lumbar=[37,19,8,2,13,29,44,55],mid=[5,-13,-30,-37,-28,-4,7,10],chest=[8,10,-2,-8,-6,-8,-9,-2],
 hip=[.665,.665,.645,.615,.572,.575,.612,.655],tA=[4,28,36,38,18,3,-11,-8],tB=[30,31,10,6,26,35,27,18],tC=[26,13,-12,-20,20,28,20,14],            # tail: degrees under the horizontal at its root, middle and end third, digitised from the footage
 f=dict(n='ftoe',y=.034,x0=[0,60,0,0,0],px=[(.265,-.20),(.34,-.12),(.45,.09),(.58,.34),(.70,.50),(.80,.67),(.90,.85)],pz=[(.265,.08),(.34,.155),(.45,.19),(.58,.205),(.70,.27),(.80,.34),(.90,.25)],
   meta=[(0,52),(.04,38),(.09,14),(.14,-8),(.18,-30),(.215,-62),(.27,-98),(.34,-116),(.45,-104),(.57,-72),(.68,-42),(.77,2),(.84,50),(.92,66)],
   paw=[(0,16),(.03,0),(.11,0),(.15,-16),(.18,-42),(.215,-78),(.27,-118),(.34,-138),(.45,-128),(.57,-100),(.68,-74),(.77,-30),(.84,16),(.92,34)],
   blade=[(0,26),(.08,8),(.15,-10),(.21,-20),(.32,-21),(.45,-15),(.60,-4),(.75,6),(.88,20),(.95,28)],bladez=[(0,-.004),(.07,.020),(.14,.026),(.21,.006),(.35,-.010),(.6,-.008),(.85,-.012)],
   toe=[(0,8),(.03,0),(.17,0),(.24,-18),(.40,-26),(.60,-20),(.80,-8),(.92,8)]),
 h=dict(n='htoe',y=.040,x0=[10,-30,30,0,0],px=[(.27,-.92),(.38,-.93),(.50,-.80),(.60,-.60),(.71,-.32),(.82,-.04),(.92,.16)],pz=[(.27,.14),(.38,.31),(.50,.39),(.60,.35),(.71,.26),(.82,.22),(.92,.16)],
   meta=[(0,36),(.04,24),(.09,4),(.14,-20),(.18,-46),(.215,-68),(.28,-92),(.38,-102),(.50,-86),(.58,-58),(.67,-14),(.76,24),(.86,50),(.94,48)],
   paw=[(0,16),(.03,0),(.10,0),(.14,-14),(.18,-46),(.215,-76),(.28,-104),(.38,-128),(.50,-124),(.60,-88),(.70,-34),(.80,10),(.88,26),(.94,26)],
   toe=[(0,8),(.03,0),(.18,0),(.24,-14),(.40,-20),(.60,-16),(.80,-4),(.92,8)]),splay=6.5,give=.016,giveat=.10,hz=.615,hx=0.,hpit=-6.5)
def gallop(P=GAL,N=2,fps=120,seed=2,log=True):
    rng=np.random.RandomState(seed); T,S=P['T'],P['S']; n=2*int(round(N*T*fps/2)); phi=np.arange(n)/n*N; C=lambda x,c:np.cos(2*np.pi*(x-c)); cur={k:K(P[k]) for k in('pelvis','lumbar','mid','chest','hip','tA','tB','tC')}; hipr=(B['femL'][1]+B['femR'][1])/2; hc=B['head'][1]; body=[]
    amp=1+rng.randn(N)*.03; A=lambda t:1+(amp[int(t)%N]-1)*np.sin(np.pi*(t%1))**2
    for t in phi:
        a=A(t); p={k:float(cur[k](t%1))*a for k in('pelvis','lumbar','mid','chest')}; p.update(yaw_pelvis=2.4*C(t,.62),yaw_lumbar=-2.0*C(t,.62),yaw_mid=-1.6*C(t,.55),roll_pelvis=2.6*C(t,.60)-2.6*C(t,.80)*.6,roll_mid=1.5*C(t,.27),yaw_chest=1.2*C(t,.20),dy=.004*C(t,.63))
        z=(fk_ax(p)['pelvis']@np.r_[hipr,1])[2]; p['dz']=float(cur['hip'](t%1))+(a-1)*.05-z-P['give']*np.exp(-((((t-P['giveat']+.5)%1)-.5)/.075)**2); body.append(p)
    # keep the centre of the trunk moving at a steady speed: the pelvis is allowed to surge against it by what the bending spine asks for
    cx=[(np.mean([(fk_ax(p)[b]@np.r_[c,1])[0] for b,c in(('pelvis',hipr),('thorax',(B['scapL'][1]+B['scapR'][1])/2),('l4',B['l4'][1]))])) for p in body]; m=np.mean(cx)
    for p,x in zip(body,cx): p['dx']=float(m-x)*.8
    for p,t in zip(body,phi): a,b,c=(float(cur[k](t%1)) for k in('tA','tB','tC')); tailaim(p,[.12,.45,.78,1.],[a,b,c,c-6],[2.5*C(t,.10),4.5*C(t,.22),7*C(t,.36),8*C(t,.44)])
    err={}; con={}
    for lg in('RH','LH','LF','RF'):
        s,k=lg[0],'f' if lg[1]=='F' else 'h'; q=1 if s=='L' else -1; L=Leg(k,s); G=P[k]; d=P['duty'][lg]; c0=TP[G['n']+s]; on=[P['on'][lg]+m+rng.randn()*.004 for m in range(N)]; xj=rng.randn(N)*.012; zj=1+rng.randn(N)*.05; con[lg]=[(a%N,(a+d)%N) for a in on]; cm,cp,ct=(per(G[a],1.) for a in('meta','paw','toe')); cs,cz=(per(G[a],1.) for a in('blade','bladez')) if k=='f' else (None,None); rr=d/G['meta'][5][0]*1.0; e=G['n']
        SX=[]
        for m in range(N):
            m1=(m+1)%N; Lg=1+(on[m1]-on[m] if m1 else on[0]+N-1-on[m]) if False else ((on[m1]+(N if m1==0 else 0))-on[m]); a=P['xon'][lg]+xj[m]; b=P['xon'][lg]+xj[m1]; kx=np.r_[d,[u for u,_ in G['px']],Lg]; off0=0.
            vx=np.r_[a-S*d,[v for _,v in G['px']],b]; vz=np.r_[0,[v*zj[m] for _,v in G['pz']],0]; SX.append((a,CubicSpline(kx,vx,bc_type=((1,-S*.92),(1,-S*.92))),CubicSpline(np.r_[d,[u for u,_ in G['pz']],Lg],vz,bc_type=((1,.55),(1,-1.0))),Lg))
        first=True; PT=np.zeros((n,3)); WP=np.zeros((n,2)); DN=np.zeros(n,bool)
        for i in list(range(n))*2:
            t=phi[i]; m,o=max(((j%N,on[j%N]+(j-j%N)) for j in range(-1,N)),key=lambda v:(v[1]<=t+1e-9,v[1])); loc_=t-o; a,fx,fz,Lg=SX[m]; st=loc_<=d; x=a-S*loc_ if st else float(fx(loc_)); z=0. if st else max(0.,float(fz(loc_))); u=None if st else (loc_-d)/(Lg-d); lp=loc_/Lg if not st else loc_; p=body[i]; M=fk_ax(p); fix={}
            if k=='f': fix={'scap'+s:float(cs(lp)),'tz_scap'+s:float(cz(lp))}
            pw=float(cp(lp)); y=q*(G['y']+(0 if st else .012*np.sin(np.pi*u))); Pt=np.array([x,y,c0[2]+z+.0008]); PT[i]=Pt; WP[i]=float(cm(lp)),pw; DN[i]=st; (L.start(M[L.par],fix,Pt,float(cm(lp)),pw) if first else 0); sol,r=L.solve(M[L.par],fix,Pt,float(cm(lp)),pw,it=40); first=False; err.setdefault(lg,{})[i]=(r,st,loc_); p.update(fix); p.update(sol); tn=('ftoes' if k=='f' else 'htoes')+s; tc=float(ct(lp)); p[tn]=-pw+tc if st else -pw*max(0,1-u*8)+tc
            spl=P['splay']*(np.sin(np.pi*min(1,loc_/d)) if st else -.3*np.sin(np.pi*u))
            for j,w in enumerate((-1.2,-.4,.4,1.2)): p[f'yaw_{e}{j}{s}']=q*spl*w
        ease(body,lg,PT,WP,DN,n/(N*T),loop=True,log=log or None)
    F0=[fk_ax(p)['thorax'] for p in body]; g=np.array([(M@np.r_[hc,1])[2] for M in F0])
    for i,p in enumerate(body):
        t=phi[i]; p['belly']=float(np.clip(.55-.55*C(t,.02),0,1.1)); p.update(neck(p,P['hz']+.016*C(t,.90),0.,P['hpit']+3.4*C(t,.32),0.,0.,dict(neck1=-14,neckb=-20,head=26),wz=.55,wp=8.)); p.update(blinkL=.16,blinkR=.16); p.update(jaw=9+1.5*C(t,.62),throat=1.,pinL=.97+.03*C(t,.4),pinR=.95+.04*C(t,.55))
    q=tailsim(body,N*T/n,True,k0=9000.,k1=5000.,damp=.45,sub=12)
    for p,u in zip(body,q): p.update(u)
    if log:
        for k,e in err.items(): st=[(v[0],round(v[2],2)) for v in e.values() if v[1]]; sw=[(v[0],round(v[2],2)) for v in e.values() if not v[1]]; print(k,'reach error mm: stance max %.1f at %.2f  swing max %.1f at %.2f'%(*max(st),*max(sw)))
    return dict(name=P['name'],fps=n/(N*T),T=N*T,loop=True,slow=4,speed=S/T,stride=S,frames=body,contacts=con,N=N,stridetime=T)
if __name__=='__main__':
    c=gallop(); F=c['frames']; print(len(F),round(c['speed'],1),'m/s')
    for k in('armL','foreL','carpL','fpawL','roll_armL','femL','tibL','metaL','hpawL','roll_femL','neck1','neckb','head'): v=np.array([p.get(k,0) for p in F]); print(k.ljust(10),v[:23:2].round(0).astype(int).tolist(),'max step',np.abs(np.diff(np.r_[v,v[0]])).max().round(1))
