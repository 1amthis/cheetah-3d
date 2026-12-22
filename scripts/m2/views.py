"""helper: views(npz,prefix,names,**kw) renders standard views in 2 parallel processes; montage()"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,subprocess,sys,numpy as np
from PIL import Image
W=paths.WORK; HERE=paths.SCRIPTS+'m2/'
# name: (dir to camera, target, ortho width, w, h)
VIEWS={'side':((.03,1,.03),(-.09,0,.47),1.72,1100,640),'front':((1,0,.05),(0,0,.47),1.0,420,640),'rear':((-1,0,.08),(0,0,.50),1.06,420,640),'tq':((.75,.62,.18),(0,0,.455),1.50,900,640),'rtq':((-.75,.62,.2),(-.06,0,.52),1.62,900,640),'top':((.0,.001,1),(-.09,0,.5),1.72,1100,360),
 'hprof':((0,1,0),(.56,0,.82),.34,700,640),'hfront':((1,0,0),(.6,0,.825),.30,600,640),'htq':((.75,.62,.12),(.57,0,.82),.33,680,640),'hlow':((.7,.45,-.45),(.6,0,.80),.30,640,640),'htop':((.35,.2,1),(.58,0,.82),.34,640,640),
 'shoulder':((.35,1,.1),(.27,.05,.55),.62,700,700),'rump':((-1,.7,.15),(-.40,.0,.52),.5,700,700),'rear2':((-1,0,.05),(-.3,0,.5),.5,560,700),'root':((-1,.8,.35),(-.45,.03,.65),.20,800,700),'mouth':((.8,.6,.0),(.66,.0,.77),.16,700,640),'nose':((.9,.35,.05),(.66,.0,.79),.09,700,640),'hip':((-.35,1,.1),(-.33,.05,.50),.62,700,700),'fpaw':((.75,.65,.35),(.335,.05,.045),.20,640,560),'hpaw':((.75,.65,.35),(-.15,.05,.04),.22,640,560),'fpfront':((1,0,.18),(.335,.05,.05),.19,600,560),'fpunder':((.15,.12,-1),(.325,.05,.02),.19,600,560),'fpside':((0,1,.05),(.33,.05,.05),.20,640,560)}
def render(J,tag,n=2):
    p=W+tag+'_jobs.json'; json.dump(J,open(p,'w'),default=float); R=[subprocess.Popen([sys.executable,HERE+'render2.py',p,str(k),str(n)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) for k in range(n)]
    for r in R:
        e=r.communicate()[1]
        if r.returncode: print(e.decode()[-900:])
def views(npz,pre,names,**kw):
    J=[]
    for n in names:
        d,t,o,w,h=VIEWS[n]; d=np.array(d,float)/np.linalg.norm(d); t=np.array(t,float); j=dict(npz=npz,out=W+f'{pre}_{n}.png',w=w,h=h,samples=14,cam=dict(loc=(t+d*5).tolist(),target=t.tolist(),ortho=o)); j.update(kw); J.append(j)
    render(J,pre); return [W+f'{pre}_{n}.png' for n in names]
def montage(out,paths,cols,h=None):
    I=[Image.open(p).convert('RGB') for p in paths]; I=[i.resize((int(i.width*h/i.height),h),3) if h else i for i in I]; rows=[I[k:k+cols] for k in range(0,len(I),cols)]; C=Image.new('RGB',(max(sum(i.width+4 for i in r) for r in rows),sum(max(i.height for i in r)+4 for r in rows)),(20,20,20)); y=0
    for r in rows:
        x=0
        for i in r: C.paste(i,(x,y)); x+=i.width+4
        y+=max(i.height for i in r)+4
    C.save(W+out,quality=90); return C.size
if __name__=='__main__':
    npz,pre=sys.argv[1:3]; npz=paths.DATA+'mesh2a.npz' if npz=='m' else npz; names=sys.argv[3].split(','); g=[] ; print(montage(pre+'.jpg',views(npz,pre,names,ground=None,**({'wire':float(__import__('os').environ['WIRE'])} if 'WIRE' in __import__('os').environ else {}),sub=int(sys.argv[6]) if len(sys.argv)>6 else 1),int(sys.argv[4]) if len(sys.argv)>4 else 3,int(sys.argv[5]) if len(sys.argv)>5 else None))
