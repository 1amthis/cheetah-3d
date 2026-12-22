"""enlarged heads from the gallop strip frames: footage above model. gheads.py out.jpg"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from strip import *
import json,clips
def main(out,c=None):
    c=c or clips.get('gallop'); d=json.load(open(paths.DATA+'gallop697.json')); w,h=420,300; Z_=1.9; N=len(c['frames'])//c['N']; ks=[67,68,69,71,65,66]; ph=[d[str(k)]['phase'] for k in ks]; ix=[int(round(p*N))%N for p in ph]; R=[]; J=[]
    from core import fk_ax,B
    from shape import Face
    cams=[]
    for k,i in zip(ks,ix):
        P=d[str(k)]['pts']; a=cv2.imread(paths.photo(GOT%'000697'+'%08d.jpg'%k)); wi,cr=np.array(P['withers'][:2]),np.array(P['croup'][:2]); no=np.array(P['nose'][:2]); s=560*.268/368*Z_*1.5; M=np.array([[s,0,70-s*no[0]],[0,s,h*.52-s*no[1]]],float); R.append(cv2.warpAffine(a,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
        T=fk_ax(c['frames'][i])['head']; nz=(T@np.r_[Face.tom(np.array([[0,0,0.]]))[0],1])[:3]; sw=1.95*w/(560*Z_*1.5); mpp=sw/w; cams.append(side(sw,(nz[0]-(w/2-70)*mpp,0,nz[2]+mpp*(h*.52-h/2)),s=1,el=3))
    ims=[shoot([c['frames'][i]],'gh%d'%n,cam,w,h,1)[0] for n,(i,cam) in enumerate(zip(ix,cams))]
    sheet([(r,comp(a,cam,w,h,0)) for r,a,cam in zip(R,ims,cams)],['%.2f'%p for p in ph],out,6)
if __name__=='__main__': main(sys.argv[1])
