"""Measures a clip on the skinned mesh itself (bones, weights and corrective shapes), every frame.
slide: how far the toe pads move over the ground while they carry the foot; through/above: lowest pad point against the ground; seam: jump from the last frame to the first against the largest normal step; faces: skin squeezed, overstretched or inside out."""
from core import *; from rig import F
_R=None
def R_():
    global _R
    if _R is None: _R=Rig()
    return _R
SK=F[(F<NS_).all(1)]; cr=lambda X:np.cross(X[SK[:,2]]-X[SK[:,0]],X[SK[:,3]]-X[SK[:,1]]); N0=cr(V0); A0=np.linalg.norm(N0,axis=1)+1e-12; OKF=~np.isin(TAG[SK[:,0]],['mouth','lidin','earin','lip','lid'])
def padsets():
    o={}; sd=V0[:NS_,1]; T=TAG[:NS_] if len(TAG)>=NS_ else TAG
    for nm,k in(('F','fore'),('H','hind')):
        for s,q in(('L',1),('R',-1)): tp=TP[('ftoe' if nm=='F' else 'htoe')+s]; m=np.isin(T,[k,k+'toe'])&(sd*q>0)&(V0[:NS_,2]<.05); toe=np.flatnonzero(m&(T==k+'toe')&(V0[:NS_,2]<.0045)&(V0[:NS_,0]>tp[0]-.002)); o[s+nm]=(toe,np.flatnonzero(m))
    return o
PS=padsets()
def skinned(c):
    R=R_(); return np.array([R.pose(p,True)[0][:NS_].astype(np.float32) for p in c['frames']])
def faces(p,X):
    M=fk(p); T=(R_().Ws@M.reshape(len(ORDER),16)).reshape(-1,4,4)[:NS_,:3,:3]; n=cr(X); r=np.linalg.norm(n,axis=1)/A0; fl=(n*np.einsum('nij,nj->ni',T[SK].mean(1),N0)).sum(1)<0; return ((r<.35)|(r>2.6)|fl)&OKF
def check(c,X=None,verbose=True):
    X=skinned(c) if X is None else X; n=len(X); dt=1/c['fps']; v=c.get('speed',0.); trav=np.array(c['x']) if 'x' in c else None; out={'name':c['name']}; St={}
    for lg,(toe,foot) in PS.items():
        low=X[:,toe,2].min(1); lowall=X[:,foot,2].min(1); con=np.zeros(n,bool); tt=np.arange(n)/n*c.get('N',1) if c.get('loop') else np.arange(n)*dt
        for a,b in c['contacts'].get(lg,[]):
            if c.get('loop'): L=c['N']; f=((tt-a)%L)<=((b-a)%L)+1e-9
            else: f=(tt>=a-1e-9)&(tt<=b+1e-9)
            con|=f; idx=np.flatnonzero(f)
            if c.get('loop') and len(idx)>1 and idx[0]==0 and idx[-1]==n-1: g=np.flatnonzero(np.diff(idx)>1); idx=np.r_[idx[g[0]+1:],idx[:g[0]+1]+n] if len(g) else idx
            w=X[idx%n][:,toe]; w=w.copy(); w[:,:,0]+=(v*idx*dt)[:,None] if trav is None else trav[idx][:,None]; cen=w[:,:,:2].mean(1); dev=np.linalg.norm(w[:,:,:2]-np.median(w[:,:,:2],0),axis=2).mean(1)*1000; St.setdefault(lg,[]).append((dev.max(),dev.mean()))
        out[lg]=dict(slide_max=float(max(a for a,_ in St.get(lg,[(0,0)]))),slide_mean=float(np.mean([b for _,b in St.get(lg,[(0,0)])])),stance_low=(float(low[con].min()*1000),float(low[con].max()*1000)) if con.any() else None,through=float(min(0,lowall.min())*1000),duty=float(con.mean()))
    out['lowest']=float(X[:,:,2].min()*1000)
    fc=np.array([faces(p,x).sum() for p,x in zip(c['frames'],X)]); out['faces']=(int(fc.max()),float(fc.mean()),round(100*fc.max()/OKF.sum(),2))
    if c.get('loop'):
        d=np.linalg.norm(np.diff(np.concatenate([X,X[:2]]),axis=0),axis=2); s=d[n-1].max()*1000; out['seam_pos']=(float(s),float(d[:n-1].max()*1000)); V_=np.diff(np.concatenate([X,X[:3]]),axis=0)/dt; a=np.linalg.norm(np.diff(V_,axis=0),axis=2).max(1); out['seam_speed']=(float(a[n-2:n].max()),float(a[:n-2].max()))
    if verbose:
        print('==',c['name'],f"{n} frames, {n*dt:.2f} s, {v:.2f} m/s"); S=c.get('stride')
        for lg in('LH','LF','RH','RF'): o=out[lg]; print(f"  {lg} slide worst {o['slide_max']:.2f} mean {o['slide_mean']:.2f} mm"+(f" ({o['slide_max']/S/10:.2f} % of stride)" if S else '')+f"; pad height in contact {o['stance_low'][0]:.1f} to {o['stance_low'][1]:.1f} mm; deepest point {o['through']:.1f} mm; on ground {o['duty']:.2f}" if o['stance_low'] else f"  {lg} no contact")
        print('  faces squeezed/stretched/flipped: worst frame',out['faces'][0],'mean %.0f, worst share %.2f %%'%out['faces'][1:],'; lowest skin point of the whole body %.1f mm'%out['lowest']); 
        if c.get('loop'): print('  seam: step %.1f mm (largest elsewhere %.1f); speed change %.2f m/s (largest elsewhere %.2f)'%(*out['seam_pos'],*out['seam_speed']))
    return out,X
def blades(c,X):
    """height of the skin over each blade's top above the line from the neck base to the middle of the back, mm, per frame"""
    px=577-V0[:NS_,0]/.0021; py=565-V0[:NS_,2]/.0021; ya=V0[:NS_,1]; T=TAG[:NS_]=='body'; f=lambda lo,hi:np.flatnonzero(T&(np.abs(ya)<.010)&(px>lo)&(px<hi)&(py<250)); a,b=f(378,392),f(520,534); o={}
    for s,q in(('L',1),('R',-1)):
        m=np.flatnonzero(T&(px>415)&(px<462)&(py<235)&(ya*q>.022)&(ya*q<.062)); h=[]
        for x in X: A,B_=x[a].mean(0),x[b].mean(0); r=(x[m,0]-B_[0])/(A[0]-B_[0]); h.append(((x[m,2]-(B_[2]+r*(A[2]-B_[2]))).max())*1000)
        o[s]=np.array(h)
    return o
JP=[b+s for b in('arm','fore','carp','fpaw','tib','meta','hpaw') for s in 'LR']; TW=[b for b in ORDER if not b.startswith(('ear','eye','lid','jaw'))]
def jumps(c):
    """sudden moves that foot checks miss, per 1/60 s. joint: third difference of joint positions (mm); twist: change of turning speed of any bone (degrees). Each with bone and time. The walk has about 45 mm and 35 degrees, the gallop 100 and 47. A loop can itself be wrong, so see snaps() too"""
    F=c['frames']; f=c['fps']/60; M=[fk(p) for p in F]; q=np.array([[(m[IX[b]]@np.r_[B[b][1],1])[:3]*1000 for b in JP] for m in M]); 
    if 'x' in c: q[:,:,0]+=np.array(c['x'])[:,None]*1000
    j=np.linalg.norm(np.diff(q,3,axis=0),axis=2); R=np.array([m[[IX[b] for b in TW]][:,:3,:3] for m in M]); D=np.einsum('tkij,tklj->tkil',R[1:],R[:-1]); w=np.stack([D[...,2,1]-D[...,1,2],D[...,0,2]-D[...,2,0],D[...,1,0]-D[...,0,1]],-1)/2; s=np.linalg.norm(w,axis=-1); w=np.degrees(w/np.maximum(s,1e-9)[...,None]*np.arctan2(s,(np.trace(D,axis1=2,axis2=3)-1)/2)[...,None]); a=np.linalg.norm(np.diff(w,axis=0),axis=-1)*f
    g=lambda y,n,o:(lambda i,k:(float(y[i,k]),n[k],round((i+o)/c['fps'],2)))(*np.unravel_index(y.argmax(),y.shape)); return dict(joint=g(j,JP,2),twist=g(a,TW,1))
LB=('arm','fore','carp','fpaw','ftoe0','tib','meta','hpaw','htoe0'); NAME=dict(fore='elbow',carp='wrist',tib='knee',meta='hock')
def limbs(c,step=120):
    """of every limb joint, seen from the body: speed (m/s) and change of movement in one step of 1/120 s (mm), per frame"""
    F=c['frames']; f=c['fps']; n=len(F); q=np.array([[(m[IX[b+s]]@np.r_[B[b+s][1],1])[:3] for b in LB for s in 'LR'] for m in map(fk,F)])
    if c.get('loop'): q=np.concatenate([q,q[:2]])
    d=np.diff(q,axis=0)*f; v=np.linalg.norm(d,axis=2); a=np.linalg.norm(np.diff(d,axis=0),axis=2)/step*(f/step)*1000; K=[x+s for x in LB for s in 'LR']; return {b:v[:,k] for k,b in enumerate(K)},{b:a[:,k] for k,b in enumerate(K)}
def snaps(c):
    """a joint that snaps although the feet are right. Each elbow, wrist, knee and hock is compared with the same joint of the other side and with the paw below it. Returns the largest values of elbow and hock, and a list of faults:
    clearly faster than its own paw (above 3 m/s only: while the animal gets up, the paws stand and the joints move); a change above 40 mm in one step that its paw does not make at that moment; a change above 30 mm that is more than twice that of the other side"""
    v,a=limbs(c); o=[]
    for j,pw in(('fore','ftoe0'),('carp','ftoe0'),('tib','htoe0'),('meta','htoe0')):
        for s,z in('LR','RL'):
            i=int(a[j+s].argmax()); m=a[j+s][i]; at='%s %s@%.2f s'%('left' if s=='L' else 'right',NAME[j],(i+1)/c['fps']); near=a[pw+s][max(0,i-1):i+2].max()
            if v[j+s].max()>1.15*v[pw+s].max() and v[j+s].max()>3.: o.append('%s: %.1f m/s, paw %.1f'%(at,v[j+s].max(),v[pw+s].max()))
            if m>40 and m>1.1*near: o.append('%s: change %.0f mm, paw %.0f'%(at,m,near))
            if m>30 and m>2*a[j+z].max(): o.append('%s: change %.0f mm, other side %.0f'%(at,m,a[j+z].max()))
    return {j:[(float(v[j+s].max()),float(a[j+s].max())) for s in 'LR'] for j in('fore','meta')},o
ALL='idle look walk trot gallop stalk sit sit_idle up_sit lie lie_idle up_lie idle_walk walk_idle walk_trot trot_walk trot_gallop gallop_trot walk_stalk stalk_walk stalk_gallop'.split()
def table(names=ALL):
    """one line per clip"""
    import clips,io,contextlib; print('clip          s     slide mm   lowest mm  skin worst %  seam step (largest elsewhere)  joint jump mm        twist degrees     elbow L|R m/s, mm      hock L|R m/s, mm')
    for n in names:
        c=clips.get(n); o,_=check(c,verbose=False); j=jumps(c); z,warn=snaps(c); s=max(o[l]['slide_max'] for l in('LH','LF','RH','RF')); print(f"{n:13s} {c['T'] if 'T' in c else len(c['frames'])/c['fps']:4.2f}  {s:6.1f}  {o['lowest']:9.1f}  {o['faces'][2]:9.2f}     "+('%5.1f (%5.1f)' % o['seam_pos'] if 'seam_pos' in o else '      -      ')+"            %4.0f %-6s@%.2f    %4.0f %-7s@%.2f"%(*j['joint'],*j['twist'])+'    '+'   '.join('%4.1f %3.0f |%5.1f %3.0f'%(*q[0],*q[1]) for q in(z['fore'],z['meta'])),flush=True)
        for w in warn: print('      !',w,flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['table']: table(); sys.exit()
    if len(sys.argv)>1:
        import clips
        for nm in sys.argv[1:]: check(clips.get(nm))
        sys.exit()
    from gaits import walk; c=walk(log=False); o,X=check(c); b=blades(c,X); print('blade L',b['L'][:30:3].round(0),'\nblade R',b['R'][:30:3].round(0)); h=np.array([fk(p)[IX['head']] for p in c['frames']]); P=(h@np.r_[B['head'][1],1])[:,:3]; print('head pivot range mm',(np.ptp(P,0)*1000).round(1),'pitch range',np.ptp([pit(m[:3,:3]) for m in h]).round(2)); t=np.array([fk(p)[IX['thorax']] for p in c['frames']]); P=(t@np.r_[B['scapL'][1]*[1,0,1],1])[:,:3]; print('chest range mm',(np.ptp(P,0)*1000).round(1))
