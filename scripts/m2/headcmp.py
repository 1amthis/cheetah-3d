"""head sheet: photo | clay at the solved camera | clay outline on the photo.  headcmp.py out.jpg keys [mesh.npz]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,glob,numpy as np,cv2
from views import render,W
from shape import *
from facepts import *
def cam(p,crop,out,npz,**kw):
    y,t,r=np.radians(p[:3]); c,s=np.cos(y),np.sin(y); A=np.array([[c,s,0],[-s,c,0],[0,0,1]]); c,s=np.cos(t),np.sin(t); B=np.array([[c,0,-s],[0,1,0],[s,0,c]]); c,s=np.cos(r),np.sin(r); C=np.array([[1,0,0],[0,c,-s],[0,s,c]]); M=C@B@A     # rows: toward camera, right, up in body axes
    e=np.exp(p[3])/(MH*HS); o=hp(0,0,0); x0,y0,x1,y1=crop; cx,cy=(x0+x1)/2,(y0+y1)/2; ctr=o+M[1]*(cx-p[4])/e-M[2]*(cy-p[5])/e; sc=kw.pop('px',900)/(x1-x0); w,h=int((x1-x0)*sc),int((y1-y0)*sc)
    R=np.stack([M[1],M[2],M[0]],1); return dict(npz=npz,out=out,w=w,h=h,samples=16,alpha=1,sub=1,cam=dict(loc=(ctr+M[0]*4).tolist(),target=ctr.tolist(),R=R.tolist(),ortho=(x1-x0)/e if w>=h else (y1-y0)/e),**kw),sc
CROP={'n614':(60,60,1000,800),'n403':(60,0,740,560),'o207':(100,100,680,620),'o46':(330,90,900,560),'o11':(200,60,700,480),'o270':(440,60,960,560)}
R=paths.REFS+'inat_large/'
def run(out,keys,npz,H=520):
    P_=json.load(open(paths.DATA+'face_points.json'))['pose']; J=[];I=[]
    for k in keys: j,sc=cam(P_[k],CROP[k],W+f'hc_{k}.png',npz); J.append(j)
    render(J,'hc'); rows=[]
    for k in keys:
        x0,y0,x1,y1=CROP[k]; a=cv2.imread(W+f'hc_{k}.png',-1); ph=cv2.imread(paths.photo(k))[y0:y1,x0:x1]; ph=cv2.resize(ph,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_CUBIC); al=a[...,3:]/255.; cl=(a[...,:3]*al+np.array([150,140,130])*(1-al)).astype(np.uint8); ov=ph.copy(); cs,_=cv2.findContours((a[...,3]>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov,cs,-1,(255,60,255),2)
        g=cv2.cvtColor(cl,cv2.COLOR_BGR2GRAY); dk=((g<70)&(a[...,3]>127)).astype(np.uint8); cs,_=cv2.findContours(dk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov,cs,-1,(60,255,255),1); r=np.concatenate([ph,cl,ov],1); rows.append(cv2.resize(r,(int(r.shape[1]*H/r.shape[0]),H),interpolation=cv2.INTER_AREA))
    w=max(r.shape[1] for r in rows); S_=np.concatenate([np.pad(r,((0,4),(0,w-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(out,S_,[1,90]); print(S_.shape)
if __name__=='__main__': run(sys.argv[1],sys.argv[2].split(','),sys.argv[3] if len(sys.argv)>3 else paths.DATA+'mesh2a.npz')
