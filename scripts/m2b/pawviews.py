"""pawviews.py out.jpg [px]: web close-ups of the paws: standing, and in the air in two gallop poses"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from headviews import *; import sheets as SH
def jobs_(px=520):
    J=[]; Zz=np.load(paths.DATA+'mesh2a.npz',allow_pickle=True); t=Zz['tag']; V=Zz['V'][:len(t)]
    for k,tg,sd,d,w in((None,'foretoe',1,(.95,.45,.35),.17),(None,'foretoe',1,(.25,1,.18),.17),(None,'hindtoe',1,(.8,.8,.3),.17),('g67','foretoe',1,(.1,1,.1),.20),('g70','hindtoe',1,(.1,1,.1),.20),('g72','foretoe',-1,(.5,-1,.2),.20)):
        p=SH.FT[k]['pose'] if k else {}; X=SH.RIGG.pose(p,True)[0][:len(t)]; c=X[(t==tg)&(V[:,1]*sd>0)].mean(0)+([-.02,0,.012] if not k else 0); d=np.array(d,float); d/=np.linalg.norm(d); J.append(dict(w=px,h=px,cam=dict(loc=(c+d*2.5).tolist(),target=c.tolist(),ortho=w,roll=0),light=L,skin=skinm(p),out=W+f'pw_{len(J)}.png',dpr=2))
    return J
def pics(px=520):
    J=jobs_(px); web(J); R=[]
    for j in J: a=cv2.imread(j['out'],-1).astype(float); al=a[...,3:]/255; R.append(cv2.resize((a[...,:3]*al+np.array([125,140,130.])*(1-al)).astype(np.uint8),(px,px),interpolation=cv2.INTER_AREA))
    return R
if __name__=='__main__': R=pics(); cv2.imwrite(sys.argv[1],np.concatenate([np.concatenate(R[:3],1),np.concatenate(R[3:],1)]),[1,90])
