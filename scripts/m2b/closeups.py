"""photo | Cycles (| web) close-ups: coat beside n66, tail end beside n583, paws beside n106. closeups.py out.jpg coat,tail,paws hairs samples [web]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import headshots as HS,glob,cv2,numpy as np; from headshots import over,run
L0=dict(soft=.05,keycol=(1,.95,.88),skycol=(.72,.79,.90),ground=(.34,.31,.22),fill=0)
# cam: target, view direction (from target), width in m; tail pose curls the end up as in n583
C={'coat':dict(ph='n66',crop=(0,0,1024,775),tg=(-.02,.095,.655),d=(.10,1,.12),w=.215,roll=28,light=dict(L0,keydir=(-.3,.9,.7),key=2.7,soft=.3,sky=.95),rad=.07),
   'tail':dict(ph='n583',crop=(530,398,810,510),tg=(-.625,0,.285),d=(-.1,1,.30),w=.50,roll=0,light=dict(L0,keydir=(-.2,1,.4),key=3.8,sky=1.0),rad=.05),
   'paws':dict(ph='n106',crop=(180,850,330,960),tg=(.345,.03,.05),d=(.95,.35,.30),w=.34,roll=0,light=dict(L0,keydir=(-.2,1,.6),key=2.4,soft=.4,sky=1.0),rad=.05)}
HN={'coat':260000,'tail':260000,'paws':420000}
def photo(k,w):
    c=C[k]; x0,y0,x1,y1=c['crop']; a=cv2.imread(paths.photo(c['ph']))[y0:y1,x0:x1]; h=int(w*(y1-y0)/(x1-x0)); return cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC if w>a.shape[1] else cv2.INTER_AREA)
def job(k,hair,sm,px,tag='cu',pose=None):
    c=C[k]; x0,y0,x1,y1=c['crop']; h=int(px*(y1-y0)/(x1-x0)); d=np.array(c['d'],float); d/=np.linalg.norm(d); t=np.array(c['tg'],float); return dict(w=px,h=h,cam=dict(loc=(t+d*3).tolist(),target=t.tolist(),ortho=c['w'],roll=c['roll']),out=HS.W+f'{tag}_{k}.png',samples=sm,hair=hair,threads=4,light=c['light'],pose=pose or {},poseName='rest',rad=c['rad'],region=dict(c=c['tg'],r=c['w']*.72))
if __name__=='__main__':
    ks=sys.argv[2].split(','); px=560; J=[job(k,int(sys.argv[3]),int(sys.argv[4]),px) for k in ks]; run(J,1,'cu'); R=[]
    for k,j in zip(ks,J): ph=photo(k,px); R.append(np.concatenate([ph,over(j['out'],np.median(np.concatenate([ph[:10].reshape(-1,3)]),0),.8)],1))
    cv2.imwrite(sys.argv[1],np.concatenate([np.pad(r,((0,4),(0,0),(0,0))) for r in R]),[1,92])
