"""sit-down: real frames (safari6, 3:08 to 3:15) over model frames at the same scale. The keeper beside the animal is blanked out completely. sitstrip.py out.jpg"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
from preview import *; import clips
S='sit/a%d.png'; PX=600.; X0,PW,PH=430,530,540
FR=[(1,'3:08.3',.15,(444,227),[(0,478),(540,478)]),(2,'3:08.9',.55,(462,227),[(0,492),(540,492)]),(3,'3:09.2',.80,(465,227),[(0,512),(540,512)]),(4,'3:09.5',1.05,(520,200),[(0,435),(150,452),(158,560),(236,560),(244,484),(420,490),(440,528),(540,528)]),
    (5,'3:10.3',1.80,(645,204),[(0,470),(180,470),(200,500),(425,505),(445,545),(540,545)]),(6,'3:13.0',2.15,(697,204),[(0,430),(250,452),(255,500),(425,505),(440,530),(540,530)]),(7,'3:14.3',2.75,(698,224),[(0,430),(140,430),(245,446),(252,486),(306,486),(310,456),(425,470),(440,512),(540,512)]),(8,'3:15.3',3.60,(700,219),[(0,430),(200,430),(206,480),(300,480),(306,452),(425,470),(440,505),(540,505)])]
c=clips.get('sit'); F=c['frames']; px=577-V0[:NS_,0]/.0021; wm=(TAG[:NS_]=='body')&(np.abs(V0[:NS_,1])<.010)&(px>430)&(px<450)&(V0[:NS_,2]>.70); R=[]
def lab(a,t): cv2.putText(a,t,(9,27),0,.75,(255,255,255),3,cv2.LINE_AA); cv2.putText(a,t,(8,26),0,.75,(20,20,20),2,cv2.LINE_AA)
P=[F[min(len(F)-1,int(round(t*c['fps'])))] for _,_,t,_,_ in FR]; C=[]
for p,(_,_,_,(wx,wy),_) in zip(P,FR): w=verts(p)[wm].mean(0); C.append(side(PW/PX,(w[0]+((wx-X0)-PW/2)/PX,0,w[2]+(wy-PH/2)/PX),s=1,el=4))
im=shoot(P,'ss',lambda i:C[i],PW,PH); top=[]; bot=[]
for (k,tx,t,_,L),a,p,cam in zip(FR,im,P,C):
    f=cv2.imread(paths.photo(S%k))[:,X0:X0+PW].copy(); y=np.arange(540); xl=np.interp(y,[q for q,_ in L],[v for _,v in L])-X0; m=np.arange(PW)[None]<xl[:,None]; f[m]=(52,48,44); f=np.clip(((f/255.)**.72)*255,0,255).astype(np.uint8); f[m]=(52,48,44); lab(f,'footage '+tx); b=comp(a,cam,PW,PH,pose=p); lab(b,'model %.2f s'%t); top.append(f); bot.append(b)
g=np.full((8,PW*4,3),20,np.uint8); O=np.concatenate([np.concatenate(top[:4],1),np.concatenate(bot[:4],1),g,np.concatenate(top[4:],1),np.concatenate(bot[4:],1)]); cv2.imwrite(sys.argv[1],O,[1,90]); print(sys.argv[1])
