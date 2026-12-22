"""Footfall diagram: when each foot is on the ground, measured on the skinned mesh of the clip, beside the times read from the reference video. footfalls.py [out.png]"""
from checks import *; import sys,clips; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# read from the video frames (REFERENCES.md): touch-down phase and share of the stride on the ground
REF=dict(walk=('video 696',dict(LH=(0,.79),LF=(.21,.73),RH=(.50,.75),RF=(.71,.75))),gallop=('video 697',dict(LF=(.10,.23),RF=(.27,.16),RH=(.56,.20),LH=(.70,.21))))
PANEL=[('walk','Walk',('LH','LF','RH','RF'),'share of a stride, 0 = left hind foot lands'),('gallop','Rotary gallop',('RH','LH','LF','RF'),'share of a stride, 0 = middle of the stretched flight'),('stalk','Stalk (no footfall times could be read from the video)',('LH','LF','RH','RF'),'share of a stride, 0 = left hind foot lands'),('trot','Trot (no cheetah footage)',('LH','RF','RH','LF'),'share of a stride, 0 = left hind foot lands')]
def measured(c):
    """touch-down phase and duty per foot, mean of the strides: the pads are at the ground and stand still over it"""
    X=skinned(c); n=len(X); N=c['N']; dt=1/c['fps']; v=c['speed']; o={}
    for lg,(toe,_) in PS.items():
        P=X[:,toe]; z=P[:,:,2].min(1); vx=(np.roll(P[:,:,0].mean(1),-1)-np.roll(P[:,:,0].mean(1),1))/(2*dt)+v; on=(z<.006)&(np.abs(vx)<max(.12*v,.12)); f=np.arange(n)/n*N; r=np.flatnonzero(on&~np.roll(on,1)); a=[]; L=[]
        for i in r:
            k=0
            while on[(i+k)%n]: k+=1
            if k>1: a.append(f[i]); L.append(k/n*N)
        ph=np.angle(np.mean(np.exp(2j*np.pi*np.array(a))))/2/np.pi%1; o[lg]=(float(ph),float(np.mean(L)))
    return o
if __name__=='__main__':
    out=sys.argv[1] if len(sys.argv)>1 else paths.OUT+'m3/footfalls.png'; plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#191919'}); fig,ax=plt.subplots(2,2,figsize=(12.5,6.2),dpi=130); BL,GR='#257de0','#9c9c9c'; NM=dict(LH='left hind',LF='left fore',RH='right hind',RF='right fore')
    for (nm,ti,leg,xl),a in zip(PANEL,ax.T.reshape(-1)):
        M=measured(clips.get(nm)); q=M['LH'][0] if nm!='gallop' else 0.; ref=REF.get(nm)
        for i,lg in enumerate(leg):
            for j,(src,cl) in enumerate(((M,BL),(ref[1] if ref else None,GR))):
                if not src: continue
                p,d=src[lg]; p=(p-(q if j==0 else 0))%1; p=p-1 if p>.985 else p; y=i+(0 if not ref else -.17+.34*j); h=.28
                for s in(-1,0,1):
                    x0,x1=max(0,p+s),min(1,p+s+d)
                    if x1>x0: a.barh(y,x1-x0,h,x0,color=cl,lw=0)
                a.text(1.02+.115*j,i,'%.2f'%d,va='center',fontsize=9)
            print(nm,lg,'clip lands %.2f, on the ground %.2f'%((M[lg][0]-q)%1,M[lg][1]),('| video %.2f, %.2f'%ref[1][lg] if ref else ''))
        a.set(xlim=(0,1),ylim=(3.6,-.75),yticks=range(4),yticklabels=[NM[l] for l in leg]); a.set_xlabel(xl,color='#666666'); a.set_title(ti,loc='left',fontsize=11); a.text(1.02,-.62,'clip',fontsize=8.5,color='#666666'); ref and a.text(1.135,-.62,'video',fontsize=8.5,color='#666666'); a.tick_params(length=0,colors='#666666'); a.tick_params(axis='y',labelcolor='#191919'); a.set_axisbelow(True); a.grid(axis='x',color='#e7e7e7',lw=.8); [s.set_visible(False) for s in a.spines.values()]
    fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in(BL,GR)],['clip, foot on the ground','reference video, foot on the ground'],loc='upper right',frameon=False,ncol=2,bbox_to_anchor=(.985,1.)); fig.suptitle('Footfalls of the clips beside the reference video',x=.012,ha='left',fontsize=13); fig.tight_layout(rect=(0,0,1,.95),w_pad=2.5); fig.savefig(out); print(out)
