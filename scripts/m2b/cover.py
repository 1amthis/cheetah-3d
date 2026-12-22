"""share of dark hair on flank and thigh: photo against web at the same camera. cover.py [cyc]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from sheets2b import *; import closeups as CU
from scipy.ndimage import gaussian_filter
def frac(a,m=None):
    y=(a[...,::-1].astype(float)@[.3,.59,.11]); y=gaussian_filter(y,.6); m=np.ones(y.shape,bool) if m is None else m; md=np.percentile(y[m],70); return ((y<.52*md)&m).sum()/m.sum()
if __name__=='__main__':
    H=900; J=[BS.job(k,0,0,H,'cv') for k in('n618','n151')]; j=CU.job('coat',0,0,560,'cv'); w=webimg(J+[j],'cv'); ph=CU.photo('coat',560); bg=np.median(ph[:10].reshape(-1,3),0); print('n66 panel photo %.3f web %.3f'%(frac(ph),frac(overw(w[2],(j['w'],j['h']),bg))))
    from fit2 import project
    from shape import K; Zz=np.load(paths.DATA+'mesh2a.npz',allow_pickle=True); V=Zz['V'][:int(Zz['nskin'])]; px=577-V[:,0]/K; py=565-V[:,2]/K
    for k,jj,wp,sd in zip(('n618','n151'),J,w,(1,-1)):
        f=BS.SH.fitobj(k); X=BS.SH.RIGG.pose(BS.pose_(k),True)[0][:len(V)]; ph=BS.photo(k,(jj['w'],jj['h'])); a=overw(wp,(jj['w'],jj['h']),BS.bgcol(k,ph)); x0,y0,x1,y1=BS.crop(k); s=jj['h']/(y1-y0)
        for nm,(a0,a1,b0,b1) in dict(flank=(520,660,240,315),thigh=(690,770,250,340),shoulder=(400,470,250,330),foreleg=(395,470,390,500),hindleg=(680,760,390,480)).items():
            i=(px>a0)&(px<a1)&(py>b0)&(py<b1)&(V[:,1]*sd>.02); q=((project(X[i],f.x[:6],f.D)-[x0,y0])*s).astype(np.float32); m=np.zeros(ph.shape[:2],np.uint8); cv2.fillConvexPoly(m,cv2.convexHull(q).astype(np.int32),1); m=cv2.erode(m,np.ones((9,9)))>0
            print(k,nm,'photo %.3f web %.3f'%(frac(ph,m),frac(a,m)))
