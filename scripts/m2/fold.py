"""Skin of the folded fore limb (upper arm drawn back, elbow bent: stalk, gathered gallop, lying). The upper arm and the elbow keep their own shape outside the ribs, the chest wall runs on under them, and the skin in between is free to slide: it is the least distorted surface between those handles (as-rigid-as-possible, with a little bending stiffness)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
FOLD=((-78,dict(scap=-13.,arm=-65.,fore=91.)),(-42,dict(scap=5.,arm=-47.,fore=95.)),(-14,dict(scap=13.,arm=-27.,fore=101.)))       # blade + upper arm angle, and the pose each shape is made for
LAT=.050; OUT=.021
def factor(q,fore):
    """weights of the three shapes: linear between their angles, growing with the bend of the elbow"""
    a=[k for k,_ in FOLD]; g=np.clip((fore-52)/38.,0,1); g=g*g*(3-2*g); w=np.zeros(3)
    if q<=a[0]: w[0]=1
    elif q>=a[2]: w[2]=np.clip(1-(q-a[2])/38.,0,1)
    else: i=0 if q<a[1] else 1; t=(q-a[i])/(a[i+1]-a[i]); w[i],w[i+1]=1-t,t
    return w*g
def ribs(R,X0,TAG,K):
    """half width of the chest wall under the shoulder, by height (px of the reference drawing)"""
    return np.array([196,220,250,280,310,335,352,366.]),np.array([.026,.054,.070,.077,.075,.062,.042,.004])
def solve(R,pose,s,it=60,log=False):
    from rig import V0,NS_,TAG,K,IX,B,F,fk,ss,segd,Z
    sg=1 if s=='L' else -1; X0=V0[:NS_]; px=np.stack([577-X0[:,0]/K,565-X0[:,2]/K],1); y0=X0[:,1]*sg; p={k+s:v for k,v in pose.items()}; Xc,M=R.pose(p); Xc=Xc[:NS_].copy(); g=lambda b,Q:np.c_[Q,np.ones(len(Q))]@M[IX[b]][:3].T; at=lambda b:(M[IX[b+s]]@np.r_[B[b+s][1],1])[:3]
    T=TAG[:NS_]; skin=np.isin(T,['body','fore']); SH,EL,CA=np.array([378,277.]),np.array([441,362.]),np.array([432,498.]); d1=EL-SH; t1=((px-SH)@d1)/(d1@d1); d2=CA-EL; t2=((px-EL)@d2)/(d2@d2); r1=segd(px,SH,EL); r2=segd(px,EL,CA)
    zr,wr=ribs(R,X0,TAG,K); elb=at('fore'); wall=np.interp(565-elb[2]/K,zr,wr); out=max(0.,wall+OUT-elb[1]*sg)            # how far the elbow has to come out to lie against the ribs instead of in them
    if log: print('elbow',elb.round(3),'wall %.3f out %.1f mm'%(wall,out*1000))
    # handles: target place and stiffness
    P=Xc.copy(); c=np.zeros(NS_); arm=g('arm'+s,X0); fo=g('fore'+s,X0); of=sg*out*np.clip(1-t2/.92,0,1)**1.3; arm[:,1]+=sg*out*np.clip(t1,0,1.1); fo[:,1]+=of;
    side=y0>.004; lat=ss((y0-LAT)/.022); inf=(T=='fore')&side; n1=d1/np.linalg.norm(d1); n2=d2/np.linalg.norm(d2); nb=n1+n2; nb/=np.linalg.norm(nb); bnd=ss(((px-EL)@nb)/44+.5); limb=arm*(1-bnd)[:,None]+fo*bnd[:,None]      # the limb as one bent tube
    ca=lat*(1-ss((r1-14)/24))*ss((t1-.30)/.45)*(1-bnd)*.55; cf=np.where(inf|(px[:,1]>352),1,0)*(1-ss((r2-34)/14))*np.maximum(ss((t2-.22)/.25),lat*ss((t2+.08)/.16)*.8); c=np.maximum(ca,cf*bnd)*side; P=np.where((c>1e-3)[:,None],limb,Xc)
    dl=np.minimum(segd(px,(446,226),(384,286)),np.minimum(r1,segd(px,EL,(436,430)))); far=ss((dl-70)/90); far=np.maximum(far,1-ss((y0-.002)/.010)); top=1-ss((px[:,1]-212)/46); front=ss((366-px[:,0])/40); top=np.maximum(top,(1-ss((y0-.018)/.045))*(px[:,1]<300)); hold=np.maximum(np.maximum(far,top),front); hold[inf]=0; hold[~side]=1; P=np.where((hold>c)[:,None],Xc,P); c=np.maximum(c,hold); fix_=inf&(t2>.52); P[fix_]=fo[fix_]; c[fix_]=1
    reg=skin&(c<.999); fr=np.flatnonzero(reg); m=np.zeros(NS_,bool); m[fr]=True; sk=R.sk; q=sk[m[sk].any(1)]; E=np.vstack([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]],q[:,[0,2]],q[:,[1,3]]]); E=E[E[:,0]!=E[:,1]]; E=np.unique(np.sort(E,1),axis=0)
    l=np.linalg.norm(X0[E[:,0]]-X0[E[:,1]],axis=1)+1e-6; we=.006/l; act=np.unique(np.r_[fr,E.ravel()]); ix=-np.ones(NS_,int); ix[act]=np.arange(len(act)); n=len(act); a,b=ix[E[:,0]],ix[E[:,1]]; L=sp.coo_matrix((np.r_[we,we,-we,-we],(np.r_[a,b,a,b],np.r_[a,b,b,a])),(n,n)).tocsr(); dg=np.asarray(L.diagonal()); Lu=sp.diags(1/dg)@L
    ca_=np.where(m[act],np.clip(c[act],0,1)**2*np.where(hold[act]>=c[act]-1e-9,60.,6.),1e5)+1e-4; bend=.35; A=(L+bend*(Lu.T@sp.diags(dg)@Lu)+sp.diags(ca_*1.)).tocsc(); X=Xc[act].copy(); V=X0[act]; Pt=P[act]; e0=V[a]-V[b]; yb=y0[act]; pxb=px[act]; free=m[act]
    # smooth starting rotations come from the first solution itself
    thM=np.linalg.inv(M[IX['thorax']]); Mt=M[IX['thorax']]; pen=np.zeros(n); tgt=X.copy(); chest=(T[act]=='body')&(yb>.004); 
    vc=np.bincount(np.r_[a,b],minlength=n)+1e-9; vs=lambda q:(np.bincount(a,q,n)+np.bincount(b,q,n))/vc                    # pressed skin gives way in its own plane instead of folding up
    for i in range(it):
        e=X[a]-X[b]; S=np.zeros((n,3,3)); h=(we[:,None,None]*np.einsum('ni,nj->nij',e0,e)); np.add.at(S,a,h); np.add.at(S,b,h); U,_,Vt=np.linalg.svd(S); Rt=np.einsum('nji,nkj->nik',Vt,U); dt=np.linalg.det(Rt)<0
        if dt.any(): Vt[dt,2]*=-1; Rt=np.einsum('nji,nkj->nik',Vt,U)
        rm=(Rt[a]+Rt[b])/2; le=np.linalg.norm(X[a]-X[b],axis=1); sh=np.clip(le/l,.28,1.); sh=.5*sh+.25*(vs(sh)[a]+vs(sh)[b]); r=(we*sh)[:,None]*np.einsum('nij,nj->ni',rm,e0); rhs=np.zeros((n,3)); np.add.at(rhs,a,r); np.add.at(rhs,b,-r)
        sm=Rt; dl0=np.asarray(Lu@V); rhs+=bend*(Lu.T@(dg[:,None]*np.einsum('nij,nj->ni',sm,dl0)))*1.
        # the chest wall keeps the skin out
        if i>=6 and i%3==0:
            q=(X-Mt[:3,3])@Mt[:3,:3]; q_=q.copy(); need=np.interp(565-q[:,2]/K,zr,wr,left=0,right=0); bad=chest&free&(q[:,1]*sg<need)&(pxb[:,0]>395); pen=np.where(bad,np.minimum(pen+1.5,12.),pen*.9); q_[:,1]=np.maximum(q[:,1]*sg,need)*sg; tgt=q_@Mt[:3,:3].T+Mt[:3,3]
            lu=sl.splu((A+sp.diags(pen)).tocsc())
        if i==0: lu=sl.splu(A)
        X=lu.solve(rhs+ca_[:,None]*Pt+pen[:,None]*tgt)
    wf=np.clip(1-c[act]*1.4,0,1)*free                                 # a last light fairing of what is still creased
    for _ in range(8): X=X+.45*wf[:,None]*((X-np.asarray(Lu@X))-X)
    Y=Xc.copy(); Y[act[free]]=X[free]; q=inf&(c>.999); Y[q]=fo[q]
    if log:
        ln=np.linalg.norm(Y[E[:,0]]-Y[E[:,1]],axis=1)/l; lo=np.linalg.norm(Xc[E[:,0]]-Xc[E[:,1]],axis=1)/l; print('free',len(fr),'stretch 1/5/50/95/99 % before',np.percentile(lo,[1,5,50,95,99]).round(2),'after',np.percentile(ln,[1,5,50,95,99]).round(2))
    return Y,M
