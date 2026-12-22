"""headviews.py out.jpg [names] [px] : fixed web views of the head in the rest pose, the angles a visitor sees most"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from webheads import *; from skinm import skinm; import bodyshots as BS; from shape import Face
L=dict(BS.L0,keydir=(-.3,.8,.55),key=3.2,sky=.85)
VW={'profile':((160,38,0),(0,-1,.02),.27),'prof20':((150,38,0),(.33,-.94,.05),.27),'front':((95,40,0),(1,-.02,.06),.215),'threeq':((130,38,0),(.78,-.62,.08),.25),'chin':((40,-28,0),(.98,-.15,-.12),.085),'whisk':((70,-20,0),(.35,-.93,-.05),.12),'eye':((116,66,-50),(.35,-.93,.05),.055),'eyeside':((116,66,-50),(0,-1,0),.055),
 'earfront':((275,95,-95),(.92,-.38,.05),.085),'earside':((275,80,-95),(0,-1,.05),.10),'earback':((275,80,-95),(-.75,-.65,.15),.10),'eyefront':((116,66,-50),(.97,-.10,.05),.055)}
def views(names,px=520,pose=None,q='',tag='hv'):
    J=[]
    for n in names:
        tg,d,w=VW[n]; t=np.array(HS_hp(*tg)); d=np.array(d,float); d/=np.linalg.norm(d); J.append(dict(w=px,h=px,cam=dict(loc=(t+d*2.5).tolist(),target=t.tolist(),ortho=w,roll=0),light=L,skin=skinm(pose or {'blinkL':.13,'blinkR':.13}),out=W+f'{tag}_{n}.png',dpr=2))
    web(J,q); R=[]
    for j in J: a=cv2.imread(j['out'],-1).astype(float); al=a[...,3:]/255; a=a[...,:3]*al+np.array([125,140,130.])*(1-al); R.append(cv2.resize(a.astype(np.uint8),(px,px),interpolation=cv2.INTER_AREA))
    return R
def HS_hp(s,h,y): return Face.tom(np.array([[s,h,y]],float))[0]
if __name__=='__main__':
    names=(sys.argv[2] if len(sys.argv)>2 and sys.argv[2] else 'profile,prof20,front,threeq,chin,whisk,eyeside,eye,earfront,earside,earback,eyefront').split(','); px=int(sys.argv[3]) if len(sys.argv)>3 else 480; R=views(names,px); n=4 if len(R)>4 else len(R); R+=[R[0]*0]*((-len(R))%n); cv2.imwrite(sys.argv[1],np.concatenate([np.concatenate(R[i:i+n],1) for i in range(0,len(R),n)]),[1,90])
