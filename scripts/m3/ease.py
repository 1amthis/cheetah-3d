"""Calms a leg over a whole clip. Solving every frame by itself makes the elbow or the knee snap when the paw is nearly out of reach: close to full length a small move of the paw needs a
large move of the joint. Here all frames of a leg are solved together. A planted foot stays where it is, the leg keeps a slight bend at full reach, the shoulder blade may give way a little,
and the joints change their speed as little as possible; a foot in the air may leave its path by some millimetres for that."""
from core import *
import scipy.sparse as ss
from scipy.sparse.linalg import spsolve
VF=('arm','fore','carp','fpaw','roll_arm','scap','tx_scap','tz_scap'); VH=('fem','tib','meta','hpaw','roll_fem')
FREE=np.array([25,25,25,25,8,7,.010,.008]); FREEH=np.array([25,25,25,25,8.])                       # how far each value may move from the frame-by-frame solution (degrees, metres)
def bend(k,s):
    """angle of the elbow or knee at which the limb is longest"""
    a,b,c=(('arm','fore','carp') if k=='f' else ('fem','tib','meta')); L=Leg(k,s); g=np.arange(-60,60,.5); d=[]
    for x in g: R=L.fwd(np.eye(4),{b+s:x}); M=dict(zip(L.b,R)); d.append(np.linalg.norm(((M[a+s]@np.r_[B[a+s][1],1])-(M[c+s]@np.r_[B[c+s][1],1]))[:3]))
    return g[int(np.argmax(d))]
def ease(body,leg,P,pitch,down,fps,loop=False,pre=(),post=(),jolt=26.,it=30,log=None,**kw):
    """body: poses; P: wanted place of the toe pivot (n,3); pitch: wanted world pitch of metapodium and paw (n,2); down: True where the foot stands; pre, post: poses of the neighbouring clips around an open clip.
    slack: least bend of elbow or knee (degrees) and firm: how strictly it is kept; top: speed (m/s) and jolt: change of movement per 1/120 s (mm) above which a joint is held back, brake: how strongly;
    air: weight of the path of a foot in the air; turn: weight of the pitch of the metapodium on the ground (the paw itself is held firmly there and close to it). A foreleg lands less straight and gives way more than a hind leg, because it folds fast right after landing. Changes `body`; returns the largest miss of a standing and of a swinging foot (mm)."""
    k,s=('f' if leg[1]=='F' else 'h'),leg[0]; slack,firm,top,brake,air,turn=({**(dict(slack=24.,firm=4.,top=8.5,brake=20.,air=.03,turn=.08) if k=='f' else dict(slack=16.,firm=1.6,top=9.,brake=4.,air=.15,turn=.35)),**kw}[q] for q in('slack','firm','top','brake','air','turn')); L=Leg(k,s); V=[v+s for v in(VF if k=='f' else VH)]; free=FREE if k=='f' else FREEH; m=len(V); np_,nq=len(pre),len(post); A=list(pre)+list(body)+list(post); n=len(A); fix=np.zeros(n,bool); fix[:np_]=True; fix[n-nq:]=True
    Mp=[fk_ax(p)[L.par] for p in A]; ex=[{q:v for q,v in p.items() if q.endswith(s) and any(b in q for b in(*CH[k][:-1],)) and q not in V and not q.startswith('Q_')} for p in A]; X0=np.array([[p.get(v,0.) for v in V] for p in A]); P=np.asarray(P,float); pitch=np.asarray(pitch,float); down=np.r_[np.zeros(np_,bool),down,np.zeros(nq,bool)]
    pad=lambda Y:np.concatenate([np.repeat(Y[:1],np_,0),Y,np.repeat(Y[-1:],nq,0)]); P=pad(P); pitch=pad(pitch); st=bend(k,s); sg=1.; kn=V.index(('fore' if k=='f' else 'tib')+s); jn=('arm','fore','carp') if k=='f' else ('fem','tib','meta'); jj=[L.b.index(q+s) for q in jn]; F=fps/120.
    # the elbow bends to larger angles from its straight position, the knee to smaller ones
    sg=1. if k=='f' else -1.
    hold=np.where(np.arange(m)<5,.25,1.6)                                 # the blade is held firmly
    # weight of the place of a foot in the air: firm next to lift-off and landing, loose half way
    dist=np.array([min([abs(i-j) if not loop else min((i-j)%n,(j-i)%n) for j in np.flatnonzero(down)] or [n]) for i in range(n)])/fps; wp=np.where(down,10.,air); wa=np.stack([np.where(down,turn,.10),np.where(down,1.2 if k=='f' else .5,.10+.5*np.exp(-dist/.012))],1); z0=TP[CH[k][-1]+s][2]*1000
    def kin(i,x):
        q={**ex[i],**dict(zip(V,x))}
        if k=='f': q['tx_scap'+s]+=.00055*q['scap'+s]; q['tz_scap'+s]-=.00004*abs(q['scap'+s])      # the rig adds this by itself (rig.expand)
        R=L.fwd(Mp[i],q); T=(R[-1]@np.r_[L.tp,1])[:3]; J=[(R[j]@np.r_[B[L.b[j]][1],1])[:3] for j in jj]; return np.r_[T*1000,pit(R[-2][:3,:3]),pit(R[-1][:3,:3]),np.concatenate(J)*1000,T*1000]
    clear=np.clip(dist-1.5/fps,0,.02)*1000                                 # 20 mm of clearance from 0.02 s after lift-off to 0.02 s before landing
    dl=np.where(free<.1,1e-4,.05); X=X0.copy(); lam=1e-2; best=None; N3=6
    def parts(X):
        Y=np.array([kin(i,X[i]) for i in range(n)]); return Y
    idx=[(i,(i+1)%n,(i+2)%n) for i in range(n if loop else n-2)]; pr=[(i,(i+1)%n) for i in range(n if loop else n-1)]
    def assemble(Y,X,jac=None):
        """residuals (and rows of the Jacobian) with the present weights"""
        r=[]; I=[]; J=[]; D=[]; row=0
        def add(v,blocks):
            nonlocal row; r.append(v); q=len(v)
            if jac is not None:
                for i,Bk in blocks: a,b=np.nonzero(Bk); I.append(row+a); J.append(i*m+b); D.append(Bk[a,b])
            row+=q
        for i in range(n):
            if fix[i]: add((X[i]-X0[i])/free*300,[(i,np.diag(300/free))]); continue
            K=jac[i] if jac is not None else None; add((Y[i,:3]-P[i]*1000)*wp[i],[(i,K[:3]*wp[i])] if K is not None else []); add(wrap(Y[i,3:5]-pitch[i])*wa[i],[(i,K[3:5]*wa[i][:,None])] if K is not None else [])
            add((X[i]-X0[i])/free*hold,[(i,np.diag(hold/free))]); b=sg*(X[i,kn]-st)-slack
            if not down[i] and Y[i,2]<z0+clear[i]: add(np.array([(Y[i,2]-z0-clear[i])*2.]),[(i,K[2:3]*2.)] if K is not None else [])      # a foot in the air stays above the ground
            if b<0: e=np.zeros((1,m)); e[0,kn]=sg*firm; add(np.array([b*firm]),[(i,e)])
        for a,b,c in idx:
            if fix[a] and fix[b] and fix[c]: continue
            d=(Y[a,5:]-2*Y[b,5:]+Y[c,5:])*F*F
            for j in range(4):
                q=d[3*j:3*j+3]; jl=(12.,jolt,jolt if k=='f' else 20.,40.)[j]; w=(.25,.10,.10,.03)[j]*(1+(np.linalg.norm(q)/jl)**2)*F*F; o=slice(5+3*j,8+3*j); add(q/F/F*w,[(a,jac[a][o]*w),(b,-2*jac[b][o]*w),(c,jac[c][o]*w)] if jac is not None else [])
            w=.05*F*F/np.minimum(free,25)*25; w[free<.1]*=.02; z=(X[a]-2*X[b]+X[c])*w; add(z,[(a,np.diag(w)),(b,np.diag(-2*w)),(c,np.diag(w))])
        for a,b in pr:
            if fix[a] and fix[b]: continue
            v=(Y[b,8:11]-Y[a,8:11])*fps/1000; q=np.linalg.norm(v)
            if q>top: u=(v/q)[None]; w=brake; g=fps/1000; add(np.array([(q-top)*w]),[(b,u@jac[b][8:11]*w*g),(a,-u@jac[a][8:11]*w*g)] if jac is not None else [])
        r=np.concatenate(r); return (r,ss.csr_matrix((np.concatenate(D),(np.concatenate(I),np.concatenate(J))),(row,n*m))) if jac is not None else r
    for _ in range(it):
        Y=parts(X); jac=[np.stack([(kin(i,X[i]+np.eye(m)[j]*dl[j])-Y[i])/dl[j] for j in range(m)],1) for i in range(n)]
        for K in jac: K[3:5]=np.where(np.abs(K[3:5])>50,0,K[3:5])
        r,J=assemble(Y,X,jac); c0=r@r; H=(J.T@J).tocsc(); g=J.T@r; ok=False
        for _ in range(6):
            dx=spsolve(H+ss.diags(H.diagonal()*lam+1e-9),-g).reshape(n,m); Xn=X+dx; rn=assemble(parts(Xn),Xn); 
            if rn@rn<c0: X=Xn; lam=max(lam*.3,1e-6); ok=True; break
            lam*=5
        if not ok or c0-rn@rn<1e-4*c0: break
    Y=parts(X); miss=np.linalg.norm(Y[:,:3]-P*1000,axis=1); own=range(np_,n-nq); toe=('ftoes' if k=='f' else 'htoes')+s
    for i in own:
        p=body[i-np_]; Y0=kin(i,X0[i]); 
        if toe in p: p[toe]=p[toe]-wrap(Y[i,4]-Y0[4])*float(np.clip(1-dist[i]*fps/6,0,1))      # the toes stay flat on the ground when the paw above them turns
        for v,x in zip(V,X[i]):
            if v in p or abs(x)>1e-9: p[v]=float(x)
    # close to the ground the toes of a foot in the air stay stretched, so that they do not dip into it; the frames next to it follow softly
    if toe in body[0]:
        t0=np.array([p.get(toe,0.) for p in body]); h=(Y[np_:n-nq,2]-z0+5)/38; low=np.where(~down[np_:n-nq]&(h<1.6),-Y[np_:n-nq,4]-np.degrees(np.arcsin(np.clip(h,0,1)))-150*np.clip((h-.45)/1.15,0,1)**2,-1e9); more=np.maximum(low-t0,0); N=len(body)
        side=lambda q,j:q[(np.arange(N)+j)%N] if loop else np.where((np.arange(N)+j>=0)&(np.arange(N)+j<N),q[np.clip(np.arange(N)+j,0,N-1)],0)
        more=np.where(down[np_:n-nq],0,np.maximum.reduce([more,.55*side(more,1),.55*side(more,-1),.2*side(more,2),.2*side(more,-2)]))
        for p,q in zip(body,more):
            if q>0: p[toe]=p.get(toe,0.)+float(q)
    o=np.array([down[i] for i in own]); q=miss[np_:n-nq]; res=(float(q[o].max()) if o.any() else 0.,float(q[~o].max()) if (~o).any() else 0.)
    if log is not None: print('  ease',leg,'foot misses mm: standing %.2f, in the air %.1f'%res,'| blade moves up to %s'%(np.abs(X-X0)[np_:n-nq,5:].max(0)*[1,1000,1000]).round(1) if k=='f' else '',flush=True)
    return res
