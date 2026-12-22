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
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        import clips
        for nm in sys.argv[1:]: check(clips.get(nm))
        sys.exit()
    from gaits import walk; c=walk(log=False); o,X=check(c); b=blades(c,X); print('blade L',b['L'][:30:3].round(0),'\nblade R',b['R'][:30:3].round(0)); h=np.array([fk(p)[IX['head']] for p in c['frames']]); P=(h@np.r_[B['head'][1],1])[:,:3]; print('head pivot range mm',(np.ptp(P,0)*1000).round(1),'pitch range',np.ptp([pit(m[:3,:3]) for m in h]).round(2)); t=np.array([fk(p)[IX['thorax']] for p in c['frames']]); P=(t@np.r_[B['scapL'][1]*[1,0,1],1])[:,:3]; print('chest range mm',(np.ptp(P,0)*1000).round(1))
