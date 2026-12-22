"""Cheetah blockout: elliptical lofts on a skeleton, smooth-unioned as an SDF, polygonised.
All stations were read off photo n618 (iNaturalist 459591228), a square side-on stand, in pixels;
K converts to metres (withers height 370 px -> 0.777 m). +X forward, +Y left, +Z up.
A pose is a dict of absolute joint positions (px, any photo) or bone rotations in degrees."""
import numpy as np, sys, json
from scipy.interpolate import PchipInterpolator
from skimage import measure
K=0.0021
P=lambda px,py: np.array([(577-px)*K,(565-py)*K])
# ---------- skeleton (rest = n618 near side) : name -> (parent, pivot px)
J={'pelvis':(None,(690,215)),'lumbar':('pelvis',(690,215)),'mid':('lumbar',(622,228)),'thorax':('mid',(550,238)),
 'neck1':('thorax',(405,238)),'neck2':('neck1',(368,200)),'head':('neck2',(338,168)),
 'tail0':('pelvis',(790,226)),'tail1':('tail0',(818,310)),'tail2':('tail1',(838,385)),'tail3':('tail2',(880,430)),'tail4':('tail3',(925,444))}
for s in 'LR':
    J.update({'scap'+s:('thorax',(437,215)),'arm'+s:('scap'+s,(376,275)),'fore'+s:('arm'+s,(437,363)),'carp'+s:('fore'+s,(432,498)),'fpaw'+s:('carp'+s,(424,548)),
     'fem'+s:('pelvis',(758,248)),'tib'+s:('fem'+s,(686,366)),'meta'+s:('tib'+s,(737,474)),'hpaw'+s:('meta'+s,(694,546))})
ORDER=list(J)
def fk(pose):
    """pose[bone]=sagittal rotation deg (+ = distal end of a downward bone swings forward); pose['yaw_'+bone]=lateral deg"""
    M={}
    for b in ORDER:
        par,pv=J[b]; c=np.array([P(*pv)[0],0,P(*pv)[1]]); t=np.radians(pose.get(b,0)); y=np.radians(pose.get('yaw_'+b,0)); r=np.radians(pose.get('roll_'+b,0))
        Ry=np.array([[np.cos(t),0,-np.sin(t)],[0,1,0],[np.sin(t),0,np.cos(t)]]); Rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]]); Rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
        L=np.eye(4); L[:3,:3]=Rz@Ry@Rx; L[:3,3]=c-L[:3,:3]@c
        if par is None:
            L[0,3]+=pose.get('dx',0); L[2,3]+=pose.get('dz',0); M[b]=L
        else: M[b]=M[par]@L
    return M
# ---------- stations: (bone or {bone:w}, px, py, half-depth px, half-width m, lateral y m)
def vs(b,x,top,bot,hw): return (b,x,(top+bot)/2,(bot-top)/2,hw,0.0)
TRUNK=[vs('thorax',388,215,318,.046),vs('thorax',404,192,340,.066),vs('thorax',425,195,350,.083),vs('thorax',452,203,353,.091),vs('thorax',482,210,356,.095),vs('thorax',510,214,356,.096),
 vs('mid',540,212,351,.094),vs('mid',570,209,342,.089),vs('mid',600,205,327,.081),vs('lumbar',630,200,303,.073),vs('lumbar',660,193,292,.070),
 vs('pelvis',690,188.5,290,.072),vs('pelvis',720,190,286,.076),vs('pelvis',750,197,283,.070),vs('pelvis',777,209,276,.050),vs('pelvis',797,226,262,.030)]
NECK=[('neck1',404,250,60,.080,0),('neck1',385,235,50,.070,0),('neck1',369,212,41,.061,0),('neck2',353,191,35,.056,0),('neck2',338,177,32,.057,0),('head',324,168,30,.062,0)]
CRAN=[('head',292,158,24,.050,0),('head',305,158,29.5,.066,0),('head',320,160,31,.074,0),('head',334,163,29,.066,0),('head',346,168,22,.044,0)]
MUZ=[('head',300,176,26,.058,0),('head',287,175,24,.045,0),('head',275,176,19.5,.034,0),('head',266,178,15.5,.028,0),('head',261,178,11.5,.022,0)]
JAW=[('head',318,190,19,.056,0),('head',303,194,14,.044,0),('head',288,197,10,.030,0),('head',276,197.5,7.5,.020,0)]
HS,HL=1.06,1.10   # head enlarged about the atlas: n618 has a small head (0.220 trunk), six-photo mean is 0.233
def hsc(st): return [(b,338+(x-338)*HS,168+(y-168)*HS,a*HS,w*HL,l*HL) for b,x,y,a,w,l in st]
CRAN,MUZ,JAW=hsc(CRAN),hsc(MUZ),hsc(JAW)
TAIL=[('pelvis',780,232,14,.028,0),('tail0',802,252,13,.026,0),('tail0',814,285,11,.024,0),('tail1',820,320,10.5,.022,0),('tail1',829,355,10,.021,0),('tail2',842,390,10,.021,0),('tail2',862,416,10,.021,0),('tail3',888,434,10.5,.022,0),('tail3',912,442,11.5,.024,0),('tail4',938,445,11.5,.024,0),('tail4',958,443,10,.021,0),('tail4',974,440,5,.010,0)]
def limb(s):
    q=1 if s=='L' else -1
    sh=[('scap'+s,436,216,15,.018,.046),('scap'+s,424,243,38,.034,.060),('scap'+s,410,275,42,.040,.070),({'scap'+s:.4,'arm'+s:.6},414,312,40,.043,.071),('arm'+s,424,345,33,.040,.071),({'arm'+s:.5,'fore'+s:.5},430,370,25,.032,.069),
        ('fore'+s,433,390,21.5,.029,.067),('fore'+s,433.5,410,19.5,.027,.065),('fore'+s,432.5,440,17,.024,.062),('fore'+s,432,470,14,.021,.059),({'fore'+s:.5,'carp'+s:.5},433,496,14,.022,.057),('carp'+s,433,512,14.5,.022,.056),('carp'+s,429,532,13.5,.021,.055),({'carp'+s:.5,'fpaw'+s:.5},424,549,13,.024,.055),('fpaw'+s,412,556,10.5,.029,.055),('fpaw'+s,400,560,7.5,.028,.055),('fpaw'+s,393,562,4.5,.022,.055)]
    hd=[('pelvis',762,226,26,.030,.040),({'pelvis':.35,'fem'+s:.65},742,258,55,.047,.052),('fem'+s,724,290,57,.050,.056),('fem'+s,717,320,48,.047,.060),('fem'+s,707,348,38,.042,.062),({'fem'+s:.5,'tib'+s:.5},703,376,32,.036,.060),('tib'+s,708,404,26,.031,.056),('tib'+s,716,430,20.5,.026,.056),('tib'+s,722,452,18,.022,.054),({'tib'+s:.5,'meta'+s:.5},729,473,18.5,.021,.051),
        ('meta'+s,722,494,16,.020,.050),('meta'+s,711,516,13.5,.019,.049),('meta'+s,701,533,13,.020,.048),({'meta'+s:.5,'hpaw'+s:.5},690,547,13.5,.024,.048),('hpaw'+s,672,554,10.5,.029,.048),('hpaw'+s,653,558,8,.028,.048),('hpaw'+s,643,560,5,.022,.048)]
    return [[(b,x,y,a,w,q*l) for b,x,y,a,w,l in S] for S in (sh,hd)]
def ears(s):
    q=1 if s=='L' else -1
    return hsc([('head',332,152,9,.017,q*.050),('head',331,145,9,.020,q*.058),('head',330,138,7.5,.018,q*.066),('head',329,132,5,.011,q*.071)])
PARTS=[('trunk',TRUNK,.020),('neck',NECK,.028),('cran',CRAN,.030),('muz',MUZ,.014),('jaw',JAW,.012),('tail',TAIL,.014)]
for s in 'LR':
    a,b=limb(s); PARTS+= [('fore'+s,a,.022),('hind'+s,b,.022),('ear'+s,ears(s),.010)]
def loft(st,M,n=7):
    C=[];A=[];B=[]
    for b,px,py,a,w,y in st:
        p=P(px,py); v=np.array([p[0],y,p[1],1]); bw=b if isinstance(b,dict) else {b:1}
        C.append(sum(W*(M[k]@v)[:3] for k,W in bw.items())); A.append(a*K); B.append(w)
    C=np.array(C); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; tt=np.interp(np.linspace(0,len(t)-1,(len(t)-1)*n+1),np.arange(len(t)),t)
    # lateral reference: the bone's own +Y
    Yv=np.array([sum(W*M[k][:3,1] for k,W in (b if isinstance(b,dict) else {b:1}).items()) for b,*_ in st])
    f=lambda Q: PchipInterpolator(t,Q,axis=0)(tt)
    return f(C),f(np.array(A)),f(np.array(B)),f(Yv)
def smin(a,b,k):
    h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def build(pose,vox=.006,parts=None):
    M=fk(pose); L=[(n,)+loft(st,M)+(k,) for n,st,k in PARTS if parts is None or n in parts]
    allp=np.concatenate([l[1] for l in L]); r=.16; lo=allp.min(0)-r; hi=allp.max(0)+r; lo[1]=min(lo[1],-.2); hi[1]=max(hi[1],.2)
    N=np.ceil((hi-lo)/vox).astype(int); F=np.full(N,.2,np.float32); ax=[lo[i]+vox*np.arange(N[i]) for i in range(3)]
    for n,C,A,B,Y,k in L:
        G=np.full(N,.2,np.float32)
        for i in range(len(C)-1):
            c0,c1=C[i],C[i+1]; d=c1-c0; ln=np.linalg.norm(d)
            if ln<1e-6: continue
            u=d/ln; R=max(A[i],A[i+1],B[i],B[i+1])+.05; mn=np.minimum(c0,c1)-R; mx=np.maximum(c0,c1)+R
            s=[slice(max(0,int((mn[j]-lo[j])/vox)),min(N[j],int((mx[j]-lo[j])/vox)+2)) for j in range(3)]
            X=np.stack(np.meshgrid(ax[0][s[0]],ax[1][s[1]],ax[2][s[2]],indexing='ij'),-1)-c0
            v=(Y[i]+Y[i+1])/2; v=v-u*(v@u); v/=np.linalg.norm(v); w=np.cross(u,v)
            q=X@u; t=np.clip(q/ln,0,1); a=A[i]+(A[i+1]-A[i])*t; b=B[i]+(B[i+1]-B[i])*t; e=np.minimum(a,b)
            z=q-t*ln; pw=X@w; pv=X@v
            k0=np.sqrt((z/e)**2+(pw/a)**2+(pv/b)**2)+1e-9; k1=np.sqrt((z/e**2)**2+(pw/a**2)**2+(pv/b**2)**2)+1e-9
            G[tuple(s)]=np.minimum(G[tuple(s)],(k0*(k0-1)/k1).astype(np.float32))
        F=smin(F,G,k)
    F=F.astype(np.float32); V,T,_,_=measure.marching_cubes(F,0,spacing=(vox,)*3); return V+lo,T[:,::-1],M
def joints(M): return {b:(M[b]@np.array([P(*J[b][1])[0],0,P(*J[b][1])[1],1]))[:3] for b in ORDER}
if __name__=='__main__':
    pose=json.loads(open(sys.argv[2]).read()) if len(sys.argv)>2 else {}
    V,T,M=build(pose); np.savez(sys.argv[1],V=V,T=T); print(len(V),len(T),V.min(0),V.max(0))
