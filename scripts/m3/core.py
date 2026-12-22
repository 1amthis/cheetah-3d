"""Motion core: legs solved to feet planted in world space, trunk moved by weight, head steadied by the neck, tail simulated.
World: the clip plays on the spot; the ground moves back at the clip's speed (m/s), so a planted foot moves at exactly minus that speed."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np
from scipy.interpolate import CubicSpline,PchipInterpolator
from rig import B,IX,ORDER,Z,V0,NS_,TAG,rotm,fk,expand,Rig
wrap=lambda a:(a+180)%360-180
pit=lambda R:np.degrees(np.arctan2(R[2,0],R[0,0]))
yaw_=lambda R:np.degrees(np.arctan2(R[1,0],R[0,0]))
rol=lambda R:np.degrees(np.arctan2(R[2,1],R[2,2]))
def loc(b,p):
    par,c=B[b]; R=rotm(p.get(b,0),p.get('yaw_'+b,0),p.get('roll_'+b,0)); L=np.eye(4); L[:3,:3]=R; L[:3,3]=c-R@c+[p.get('tx_'+b,0),0,p.get('tz_'+b,0)]; return L
def per(keys,n=1.):
    """smooth periodic curve through (phase,value) keys, period n; monotone between keys, so no overshoot"""
    k=sorted(keys); x=np.array([a for a,_ in k],float); y=np.array([b for _,b in k],float); X=np.r_[x[-3:]-n,x,x[:3]+n]; Y=np.r_[y[-3:],y,y[:3]]; f=PchipInterpolator(X,Y); g=np.linspace(x[0],x[0]+n,241)[:-1]; v=f((g-x[0])%n+x[0]); from scipy.ndimage import gaussian_filter1d as G; v=G(v,3.2*1./n if n>1 else 3.2,mode='wrap'); s=CubicSpline(np.r_[g,g[0]+n],np.r_[v,v[0]],bc_type='periodic'); return lambda t:s((np.asarray(t)-x[0])%n+x[0])
TP={}                                                                     # toe pivot (rest): mean of the four toe roots; the foot rolls about it
for nm in('ftoe','htoe'):
    for s in 'LR': TP[nm+s]=np.mean([B[f'{nm}{t}{s}'][1] for t in range(4)],0)
CH={'f':('scap','arm','fore','carp','fpaw','ftoe'),'h':('fem','tib','meta','hpaw','htoe')}
BND={'f':np.array([[-100,75],[-34,150],[-190,75],[-130,110],[-32,32]],float).T,'h':np.array([[-95,70],[-110,46],[-49,130],[-130,110],[-30,30]],float).T}
class Leg:
    """solves one leg: toe pivot at a world point, world pitch of the metapodium and of the paw as asked"""
    def __init__(s,kind,side): s.k,s.s=kind,side; s.b=[q+side for q in CH[kind][:-1]]; s.par='thorax' if kind=='f' else 'pelvis'; s.tp=TP[CH[kind][-1]+side]; s.v=(('arm','fore','carp','fpaw','roll_arm') if kind=='f' else ('fem','tib','meta','hpaw','roll_fem')); s.x=None
    def fwd(s,Mp,p):
        M=Mp; R=[]
        for b in s.b: M=M@loc(b,p); R.append(M)
        return R
    def start(s,Mp,fix,P,meta,paw):
        """best of several starting postures, nearest to a natural bend"""
        G=[(a,f,0,0,0) for a in(-60,-20,20) for f in(10,60,110)] if s.k=='f' else [(a,f,30,0,0) for a in(-30,10,40) for f in(-70,-20,20)]; best=None
        for g in G:
            q,r=s.solve(Mp,fix,P,meta,paw,x0=g,it=40); c=r+.02*np.abs(s.x[:2]).sum()+.3*abs(s.x[4])
            if best is None or c<best[0]: best=(c,s.x.copy())
        s.x=best[1]
    def solve(s,Mp,fix,P,meta,paw,x0=None,it=30):
        """fix: given local angles (blade), P world point (3), meta/paw world pitch in degrees"""
        x=np.array(x0 if x0 is not None else s.x if s.x is not None else [0,0,0,0,0],float); names=[v+s.s if v[:5]!='roll_' else v+s.s for v in s.v]; w=np.array([1,1,1,.0012,.0012])*1000
        def res(x):
            p=dict(fix); p.update(zip(names,x)); R=s.fwd(Mp,p); T=(R[-1]@np.r_[s.tp,1])[:3]; return np.r_[T-P,wrap(pit(R[-2][:3,:3])-meta),wrap(pit(R[-1][:3,:3])-paw)]*w
        r=res(x); lam=1e-3
        for _ in range(it):
            J=np.stack([(res(x+d)-r)/.05 for d in np.eye(5)*.05],1); A=J.T@J; dx=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-6),-J.T@r); dx=np.clip(dx,-12,12)
            xn=np.clip(x+dx,*BND[s.k]); r2=res(xn)
            if r2@r2<r@r: x=xn; r=r2; lam=max(lam*.3,1e-7)
            else: lam*=6
            if r@r<1e-6: break
        s.x=x; return dict(zip(names,x)),float(np.linalg.norm(r[:3]))              # leftover distance in mm
def spine(p,tz,ty,tpit,tyaw,trol,base):
    """add spine angles so that the chest (blade pivot line) reaches height tz, side offset ty and world pitch/yaw/roll, starting from `base` and changing as little as possible"""
    V=['lumbar','mid','chest','yaw_lumbar','yaw_mid','yaw_chest','roll_mid','roll_chest']; c=(B['scapL'][1]+B['scapR'][1])/2; b0=np.array([base.get(v,0) for v in V],float); x=b0.copy()
    def f(x): q=dict(p); q.update(zip(V,x)); M=fk_ax(q); T=M['thorax']; P=(T@np.r_[c,1])[:3]; R=T[:3,:3]; return np.r_[(P[2]-tz)*1000,(P[1]-ty)*1000,(pit(R)-tpit)*6,(yaw_(R)-tyaw)*6,(rol(R)-trol)*6,(x-b0)*np.array([.5,.4,.5,.5,.4,.5,.5,.5])]
    r=f(x)
    for _ in range(5): J=np.stack([(f(x+d)-r)/.05 for d in np.eye(8)*.05],1); x=x+np.linalg.lstsq(J,-r,rcond=None)[0]; r=f(x)
    return dict(zip(V,x))
AX=[b for b in ORDER if b in('pelvis','l1','l2','l3','l4','t1','thorax','neck1','neck2','neck3','head')]
def fk_ax(p):
    p=expand(p); M={}
    for b in AX:
        L=loc(b,p)
        if b=='pelvis': L[0,3]+=p.get('dx',0); L[1,3]+=p.get('dy',0); L[2,3]+=p.get('dz',0); M[b]=L
        else: M[b]=M[B[b][0]]@L
    return M
def neck(p,hz,hy,hpit,hyaw,hrol,base,wz=1.,wp=6.):
    """neck angles that hold the head at height hz, side hy and a fixed world attitude while the chest moves"""
    V=['neck1','neckb','head','yaw_neck1','yaw_neckb','yaw_head','roll_neckb','roll_head']; c=B['head'][1]; b0=np.array([base.get(v,0) for v in V],float); x=b0.copy()
    def f(x): q=dict(p); q.update(zip(V,x)); T=fk_ax(q)['head']; P=(T@np.r_[c,1])[:3]; R=T[:3,:3]; return np.r_[(P[2]-hz)*1000*wz,(P[1]-hy)*1000*wz,wrap(pit(R)-hpit)*wp,wrap(yaw_(R)-hyaw)*wp,wrap(rol(R)-hrol)*wp,(x-b0)*np.array([.8,.8,.5,.8,.6,.5,.5,.4])]
    r=f(x)
    for _ in range(6): J=np.stack([(f(x+d)-r)/.05 for d in np.eye(8)*.05],1); x=x+np.linalg.lstsq(J,-r,rcond=None)[0]; r=f(x)
    return dict(zip(V,x))
# ---------------- tail: ten links, each pulled toward the posed direction of its parent, with weight, drag and bending resistance
TB=[f'tail{i}' for i in range(10)]
def tailsim(poses,dt,loop,speed=0.,k0=165.,k1=52.,damp=.17,sub=8,grav=1.6,cycles=5,floor=None):
    """poses already hold the wanted resting shape (tl0..tl4, yaw_tl*); returns Q_tail* rotations. stiffness k0 at the root falls to k1 at the tip (1/s^2 scaled), damping ratio `damp` against the parent, drag against the air"""
    n=len(poses); c=[B[b][1] for b in TB]; tip=c[-1]+np.array([-.06,0,0]); R0=[c[i+1]-c[i] for i in range(9)]+[tip-c[-1]]; ln=[np.linalg.norm(r) for r in R0]; r0=[r/l for r,l in zip(R0,ln)]; E=[expand(p) for p in poses]
    base=[]; lr=[]
    for p,e in zip(poses,E):
        L=np.eye(4); L[:3,:3]=rotm(e.get('pelvis',0),e.get('yaw_pelvis',0),e.get('roll_pelvis',0)); q=B['pelvis'][1]; L[:3,3]=q-L[:3,:3]@q+[e.get('dx',0),e.get('dy',0),e.get('dz',0)]; base.append(L); lr.append([rotm(e.get(b,0),e.get('yaw_'+b,0),e.get('roll_'+b,0)) for b in TB])
    base=np.array(base); lr=np.array(lr); nt=n*sub*(cycles if loop else 1); h=dt/sub
    def at(A,j):
        a=j/sub; i=int(a); f=a-i; return A[i%n]*(1-f)+A[(i+1)%n if loop else min(i+1,n-1)]*f
    def orth(R): u,_,v=np.linalg.svd(R); return u@v
    def target(B0,Rl,dirs=None):
        """directions of all links for a rigid chain"""
        R=B0[:3,:3]; D=[]
        for i in range(10): R=R@orth(Rl[i]); D.append(R@r0[i])
        return D
    d=np.array(target(base[0],lr[0])); w=np.zeros((10,3)); prevP=None; vP=np.zeros(3); aP=np.zeros(3); out=[None]*n; KA=np.array([np.linspace(a,b,10) for a,b in zip(np.broadcast_to(k0,n),np.broadcast_to(k1,n))]); DA=np.broadcast_to(damp,n); pbase=None
    if not loop: lead=int(.6/h); seq=[0]*lead+list(range(nt))
    else: seq=list(range(nt))
    for q_,j in enumerate(seq):
        B0=at(base,j); Rl=at(lr,j); fi=min(j//sub,n-1) if not loop else (j//sub)%n; ks=KA[fi]; dm=DA[fi]; P=(B0@np.r_[c[0],1])[:3]
        if prevP is not None: v=(P-prevP)/h; aP=.6*aP+.4*np.clip((v-vP)/h,-60,60); vP=v
        prevP=P; Rpar=B0[:3,:3]; new=d.copy(); alp=[]
        for i in range(10):
            # wanted direction: the parent's actual direction bent by the posed local rotation
            goal=Rpar@orth(Rl[i])@r0[i]; pull=np.cross(d[i],goal)*ks[i]; mass=(10-i)/10; body=np.cross(d[i],-aP*(.55+.45*mass)*.9)/max(.35,.7); g=np.cross(d[i],np.array([0,0,-1.]))*0.; drag=-w[i]*(2*dm*np.sqrt(ks[i])+.9); wp=w[i-1] if i else np.zeros(3); cpl=(wp-w[i])*2.2*(1 if i else 0)
            acc=pull+body+g+drag+cpl; w[i]=w[i]+acc*h; w[i]-=d[i]*(w[i]@d[i]); x=d[i]+np.cross(w[i],d[i])*h; d[i]=x/np.linalg.norm(x)
            if floor is not None:                                         # the tail lies on the ground instead of passing through it: `floor` = radius of the haired tail
                if i==0: J0=P
                fl=floor*(1.15-.35*i/9); lo=(fl-J0[2])/ln[i]
                if d[i][2]<lo: h_=d[i][:2]; k_=np.sqrt(max(1e-6,1-min(lo,.98)**2))/max(1e-6,np.linalg.norm(h_)); d[i]=np.r_[h_*k_,min(lo,.98)]; w[i]*=np.array([.6,.6,.90])
                J0=J0+d[i]*ln[i]
            # rotation that carries the posed frame onto the simulated direction
            a_=Rpar@orth(Rl[i]); s_=a_@r0[i]; v_=np.cross(s_,d[i]); cc=s_@d[i]; K_=np.array([[0,-v_[2],v_[1]],[v_[2],0,-v_[0]],[-v_[1],v_[0],0]]); Rw=(np.eye(3)+K_+K_@K_/(1+cc))@a_; Rn=Rw
            if j%sub==0 and (not loop or j>=n*sub*(cycles-1)): out[(j//sub)%n if loop else j//sub]=out[(j//sub)%n if loop else j//sub] or {}; out[(j//sub)%n if loop else j//sub]['Q_'+TB[i]]=Rpar.T@Rw
            Rpar=Rn
    return out
_c=[B[b][1] for b in TB]+[B[TB[-1]][1]+np.array([-.06,0,0])]; TH0=[np.degrees(np.arctan2((_c[i+1]-_c[i])[0],-(_c[i+1]-_c[i])[2])) for i in range(10)]
TS=np.array([.06,.12,.21,.30,.40,.50,.60,.70,.80,.92])
def tailaim(p,s,below,yaw=None):
    """points the tail: `below` = degrees under the horizontal (minus = rising) at the fractions `s` of its length, in the world, whatever the pelvis does; yaw = sideways degrees"""
    W_=-(90-np.interp(TS,s,below))-np.array(TH0); W_=(W_+180)%360-180; W_=np.where(W_>120,W_-360,W_); prev=p.get('pelvis',0)
    for i,b in enumerate(TB): p[b]=float(W_[i]-prev); prev=W_[i]
    if yaw is not None: y=np.interp(TS,s,yaw); [p.__setitem__('yaw_'+b,float(y[i]-(y[i-1] if i else 0))) for i,b in enumerate(TB)]
