"""real frames over model frames at the same phase of the stride. strip.py walk|gallop|... out.jpg"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from preview import *
GOT=paths.REFS+'got10k/GOT-10k_Train_%s/'
def real(seq,f,flip,wpx,hpx,span,gy=.93):
    """crop around the tracked box, scaled so that the box height is `span` of the panel height"""
    d=GOT%seq; a=cv2.imread(paths.photo(d+'%08d.jpg'%f)); g=np.loadtxt(paths.photo(d+'groundtruth.txt'),delimiter=',')[f-1]; x,y,w,h=g; s=hpx*span/h; cx,by=x+w/2,y+h; M=np.array([[s,0,wpx/2-s*cx],[0,s,hpx*gy-s*by]]); b=cv2.warpAffine(a,M,(wpx,hpx),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); return b[:,::-1] if flip else b
def sheet(rows,labels,out,cols):
    """rows: list of (real,model); wraps to `cols` columns"""
    P=[]
    for (r,m),l in zip(rows,labels):
        r,m=r.copy(),m.copy(); [(cv2.putText(q,t,(7,20),0,.5,(0,0,0),3,cv2.LINE_AA),cv2.putText(q,t,(7,20),0,.5,(255,255,255),1,cv2.LINE_AA)) for q,t in((r,'footage  '+l),(m,'model  '+l))]; P.append(np.concatenate([r,m]))
    P+=[P[0]*0+24]*((-len(P))%cols); cv2.imwrite(out,np.concatenate([np.pad(np.concatenate(P[i:i+cols],1),((0,6),(0,0),(0,0)),constant_values=24) for i in range(0,len(P),cols)]),[1,90]); print(out)
def walk_strip(out,c=None,step=2):
    from gaits import walk
    c=c or walk(log=False); w,h=500,300; fs=list(range(65,83,step)); fs=fs[:9]; ph=[(f-64.7)/17.9 for f in fs]; n=len(c['frames'])//c['N']; ix=[int(round(p*n))%len(c['frames']) for p in ph]; cam=side(1.72,(-.10,0,.38),s=-1,el=5); im=shoot([c['frames'][i] for i in ix],'ws',cam,w,h,2)
    sheet([(real('000696',f,False,w,h,.80),comp(a,cam,w,h,c['speed']*i/c['fps'],pose=c['frames'][i])) for f,a,i in zip(fs,im,ix)],['%.2f of stride'%p for p in ph],out,3)
def gallop_strip(out,c=None):
    import json,clips; c=c or clips.get('gallop'); d=json.load(open(paths.DATA+'gallop697.json')); w,h=560,320; N=len(c['frames'])//c['N']; ks=[67,68,69,70,71,72,65,66]; cam=side(2.12,(-.10,0,.42),s=1,el=3); ph=[d[str(k)]['phase'] for k in ks]; ix=[int(round(p*N))%N for p in ph]; im=shoot([c['frames'][i] for i in ix],'gs',cam,w,h,2)
    R=[]
    for k in ks:                                                          # crop to the digitised animal: hip and shoulder fixed in the panel, one scale for all
        P=d[str(k)]['pts']; a=cv2.imread(paths.photo(GOT%'000697'+'%08d.jpg'%k)); wi,cr=np.array(P['withers'][:2]),np.array(P['croup'][:2]); s=w*.268/368*1.95/2.12; m=(wi+cr)/2; M=np.array([[s,0,w-s*1920],[0,s,h*.26-s*(m[1]*.5+.5*455)]],float); R.append(cv2.warpAffine(a,M,(w,h),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE))
    sheet([(r,comp(a,cam,w,h,-c['speed']*i/c['fps'],pose=c['frames'][i])) for r,a,i in zip(R,im,ix)],['%.2f of stride'%p for p in ph],out,2)
# 695, frames 1 to 6: a stalk that is already hurrying. For every frame: photo pixel of the nose, the root of the tail and the phase of the stride, read by eye from the feet above the grass
ST695={1:.72,2:.90,3:1.03,4:.16,5:.32,6:.64}
def stalk_strip(out,c=None):
    import clips; c=c or clips.get('stalk'); w,h=560,300; n=len(c['frames'])//c['N']; ks=list(ST695); ix=[int(round(ST695[k]*n))%n for k in ks]; cam=side(1.95,(-.13,0,.33),s=1,el=4); im=shoot([c['frames'][i] for i in ix],'ss',cam,w,h,2)
    sheet([(real('000695',k,False,w,h,.62,gy=.90),comp(a,cam,w,h,-c['speed']*i/c['fps'],pose=c['frames'][i])) for k,a,i in zip(ks,im,ix)],['frame %d'%k for k in ks],out,3)
def launch_strip(out,c=None,off=.21):
    """the launch beside 695, frames 5 to 16: both run in real time (10 pictures a second) with one fixed offset, so the timing is compared as well as the poses"""
    import clips; c=c or clips.get('stalk_gallop'); w,h=560,300; ks=list(range(5,17)); ts=[(k-1)/10+off for k in ks]; ix=[int(round(x*c['fps'])) for x in ts]; cam=side(1.98,(-.13,0,.33),s=1,el=4); im=shoot([c['frames'][i] for i in ix],'ls',cam,w,h,2); g=np.loadtxt(paths.photo(GOT%'000695'+'groundtruth.txt'),delimiter=','); R=[]
    for k in ks: x,y,bw,bh=g[k-1]; s=w/1.98*1.90/458; a=cv2.imread(paths.photo(GOT%'000695'+'%08d.jpg'%k)); R.append(cv2.warpAffine(a,np.array([[s,0,w/2-s*(x+bw/2)],[0,s,h*.88-s*(y+bh)]]),(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    sheet([(r,comp(a,cam,w,h,-c['x'][i],pose=c['frames'][i])) for r,a,i in zip(R,im,ix)],['video %.1f s, clip %.2f s'%((k-1)/10,x) for k,x in zip(ks,ts)],out,3)
if __name__=='__main__': globals()[sys.argv[1]+'_strip'](sys.argv[2])
